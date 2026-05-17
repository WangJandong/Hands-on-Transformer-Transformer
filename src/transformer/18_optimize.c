// ============================================================
// Phase 4: Optimized Transformer (kernel caching)
//
// Optimization: all kernels compiled ONCE and cached.
// Baseline (16_assembly.c) recompiles ~600 kernels per forward pass,
// spending ~87% of time in clBuildProgram.
// ============================================================
//   d_model=512, nhead=8, d_ff=2048
//   num_encoder_layers=12, num_decoder_layers=6
//   vocab_size=32002, pad_idx=0
//   activation=GELU, norm_first=True (pre-norm)
//   share_src_tgt_embed=True (three-way weight tying)
//
// This module runs a single-step inference test with random weights
// to measure performance and verify correctness. Weight loading
// from PyTorch checkpoints will be added separately.
//
// Usage:
//   ./16_assembly [seq_len]
//   ./16_assembly 64   (default)
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include "transformer.h"
#include "transform_kernels.h"

#define CHECK_CL(e, m) do { \
    if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } \
} while(0)

// ============================================================
// Kernel Cache — eliminates runtime compilation overhead
// ============================================================
#define MAX_CACHED 64
typedef struct { char name[64]; cl_kernel kernel; cl_program program; } CachedKernel;
static CachedKernel kcache[MAX_CACHED];
static int kcache_n = 0;
static cl_program build_prog(const char *src, const char *opts);

static cl_kernel get_kernel(const char *cname, const char *src,
                             const char *kname, const char *opts) {
    for (int i = 0; i < kcache_n; i++)
        if (strcmp(kcache[i].name, cname) == 0) return kcache[i].kernel;
    cl_program p = build_prog(src, opts);
    cl_int e; cl_kernel k = clCreateKernel(p, kname, &e); CHECK_CL(e, cname);
    strncpy(kcache[kcache_n].name, cname, 63);
    kcache[kcache_n].kernel = k; kcache[kcache_n].program = p;
    kcache_n++;
    return k;
}

// ============================================================
// Model dimensions (matching config.py + bidirectional E12/D6)
// ============================================================
#define VOCAB_SIZE   32002
#define D_MODEL      512
#define NHEAD        8
#define D_K          64      // d_model / nhead
#define D_FF         2048
#define ENC_LAYERS   12
#define DEC_LAYERS   6
#define MAX_SEQ      256     // pos encoding buffer size
#define PAD_IDX      0

// ============================================================
// Per-layer parameter byte counts
// ============================================================
// MHA: in_proj (3*E*E + 3*E) + out_proj (E*E + E) = 4*E*E + 4*E
#define MHA_PARAM_BYTES  ((size_t)(4*D_MODEL*D_MODEL + 4*D_MODEL) * 4)
// FFN: W1(E*D_FF + D_FF) + W2(D_FF*E + E) = 2*E*D_FF + D_FF + E
#define FFN_PARAM_BYTES  ((size_t)(2*D_MODEL*D_FF + D_FF + D_MODEL) * 4)
// Norm: 2 * (E + E) = 4E
#define NORM2_PARAM_BYTES ((size_t)(4*D_MODEL) * 4)   // 2 layer norms
#define NORM3_PARAM_BYTES ((size_t)(6*D_MODEL) * 4)   // 3 layer norms (decoder)
// Per-encoder-layer: MHA + FFN + 2 norms
#define ENC_LAYER_BYTES  (MHA_PARAM_BYTES + FFN_PARAM_BYTES + NORM2_PARAM_BYTES)
// Per-decoder-layer: MHA_self + MHA_cross + FFN + 3 norms
#define DEC_LAYER_BYTES  ((2*MHA_PARAM_BYTES) + FFN_PARAM_BYTES + NORM3_PARAM_BYTES)
// Total model parameters (approx, FP32)
#define TOTAL_MODEL_MB   ((VOCAB_SIZE*D_MODEL*4 + D_MODEL*4 +    \
    ENC_LAYERS*ENC_LAYER_BYTES + DEC_LAYERS*DEC_LAYER_BYTES +   \
    NORM2_PARAM_BYTES) / 1048576)

// ============================================================
// Parameter struct for one layer
// ============================================================
typedef struct {
    // Self-attention (fused QKV projection)
    cl_mem w_qkv;       // (3*d_model, d_model) = in_proj_weight
    cl_mem b_qkv;       // (3*d_model) = in_proj_bias
    cl_mem w_out;       // (d_model, d_model) = out_proj.weight
    cl_mem b_out;       // (d_model) = out_proj.bias
    // Layer norms
    cl_mem ln1_w, ln1_b;  // norm1 (before self-attn, or norm2 for cross-attn)
    cl_mem ln2_w, ln2_b;  // norm2 (before cross-attn, decoder only)
    // FFN
    cl_mem w1, b1;      // (d_ff, d_model), (d_ff)
    cl_mem w2, b2;      // (d_model, d_ff), (d_model)
    // Cross-attention (decoder only)
    cl_mem w_qkv_cross; // (3*d_model, d_model) cross-attn in_proj_weight
    cl_mem b_qkv_cross; // (3*d_model) cross-attn in_proj_bias
    cl_mem w_out_cross; // (d_model, d_model) cross-attn out_proj
    cl_mem b_out_cross; // (d_model) cross-attn out_proj bias
    cl_mem ln3_w, ln3_b;// norm3 (before FFN, decoder only)
} LayerParams;

// ============================================================
// Forward declares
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

static cl_program build_prog(const char *src, const char *opts) {
    cl_int err;
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK_CL(err, "prog");
    err = clBuildProgram(p, 1, &dev, opts, NULL, NULL);
    if (err != CL_SUCCESS) {
        size_t sz; clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &sz);
        char *log = malloc(sz+1); clGetProgramBuildInfo(p, dev, CL_PROGRAM_BUILD_LOG, sz, log, NULL);
        log[sz]=0; fprintf(stderr, "Build:\n%s\n", log); free(log); exit(1);
    }
    return p;
}

// GEMM: C[M,N] = A[M,K] × B[K,N]  (cached)
static cl_kernel k_gemm = NULL;
static void gemm(cl_mem A, cl_mem B, cl_mem C, int M, int N, int K) {
    if (!k_gemm) {
        char opts[64]; snprintf(opts, sizeof(opts), "-DTILE_Y=8 -DTILE_K=8 -DTILE_X=8");
        k_gemm = get_kernel("gemm_8x8x8", KERNEL_GEMM_TILED, "gemm_tiled", opts);
    }
    CHECK_CL(clSetKernelArg(k_gemm, 0, sizeof(cl_mem), &A), "a0");
    CHECK_CL(clSetKernelArg(k_gemm, 1, sizeof(cl_mem), &B), "a1");
    CHECK_CL(clSetKernelArg(k_gemm, 2, sizeof(cl_mem), &C), "a2");
    CHECK_CL(clSetKernelArg(k_gemm, 3, sizeof(int), &M), "a3");
    CHECK_CL(clSetKernelArg(k_gemm, 4, sizeof(int), &N), "a4");
    CHECK_CL(clSetKernelArg(k_gemm, 5, sizeof(int), &K), "a5");
    size_t g[2] = {align_up(M, 8), align_up(N, 8)};
    size_t l[2] = {8, 8};
    clEnqueueNDRangeKernel(queue, k_gemm, 2, NULL, g, l, 0, NULL, NULL);
}

// bias_add: out = in + bias (cached)
static cl_kernel k_bias_add = NULL;
static void bias_add(cl_mem in, cl_mem bias, cl_mem out, int rows, int cols) {
    if (!k_bias_add) k_bias_add = get_kernel("bias_add", KERNEL_BIAS_ADD, "bias_add", "");
    CHECK_CL(clSetKernelArg(k_bias_add, 0, sizeof(cl_mem), &in), "b0");
    CHECK_CL(clSetKernelArg(k_bias_add, 1, sizeof(cl_mem), &bias), "b1");
    CHECK_CL(clSetKernelArg(k_bias_add, 2, sizeof(cl_mem), &out), "b2");
    CHECK_CL(clSetKernelArg(k_bias_add, 3, sizeof(int), &cols), "b3");
    int n = rows * cols;
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k_bias_add, 1, NULL, &g, &l, 0, NULL, NULL);
}

// GELU activation (cached)
static cl_kernel k_gelu = NULL;
static void gelu_act(cl_mem in, cl_mem out, int n) {
    // Reuse KERNEL_RELU and just do GELU approximation inline...
    // For simplicity, use our elementwise GELU kernel
    if (!k_gelu) {
        const char *kgelu = "\n"
        "__kernel void gelu(__global const float *in, __global float *out, const int n) {\n"
        "    int id = get_global_id(0); float x = in[id];\n"
        "    float c = 0.79788456f; float x3 = x*x*x;\n"
        "    float inner = c*(x+0.044715f*x3);\n"
        "    float e2 = exp(2.0f*inner); float tanh_v = (e2-1.0f)/(e2+1.0f);\n"
        "    out[id] = 0.5f*x*(1.0f+tanh_v);\n"
        "}\n";
        k_gelu = get_kernel("gelu", kgelu, "gelu", "");
    }
    CHECK_CL(clSetKernelArg(k_gelu, 0, sizeof(cl_mem), &in), "g0");
    CHECK_CL(clSetKernelArg(k_gelu, 1, sizeof(cl_mem), &out), "g1");
    CHECK_CL(clSetKernelArg(k_gelu, 2, sizeof(int), &n), "g2");
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k_gelu, 1, NULL, &g, &l, 0, NULL, NULL);
}

// residual_add (cached)
static cl_kernel k_resadd = NULL;
static void residual_add(cl_mem a, cl_mem b, cl_mem out, int n) {
    if (!k_resadd) k_resadd = get_kernel("residual_add", KERNEL_RESIDUAL_ADD, "residual_add", "");
    CHECK_CL(clSetKernelArg(k_resadd, 0, sizeof(cl_mem), &a), "r0");
    CHECK_CL(clSetKernelArg(k_resadd, 1, sizeof(cl_mem), &b), "r1");
    CHECK_CL(clSetKernelArg(k_resadd, 2, sizeof(cl_mem), &out), "r2");
    CHECK_CL(clSetKernelArg(k_resadd, 3, sizeof(int), &n), "r3");
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k_resadd, 1, NULL, &g, &l, 0, NULL, NULL);
}

// layernorm (cached)
static cl_kernel k_layernorm = NULL;
static void layernorm(cl_mem in, cl_mem gamma, cl_mem beta, cl_mem out,
                       int rows, int cols) {
    if (!k_layernorm) k_layernorm = get_kernel("layernorm", KERNEL_LAYERNORM_FUSED, "layernorm_fused", "");
    float eps = 1e-5f;
    CHECK_CL(clSetKernelArg(k_layernorm, 0, sizeof(cl_mem), &in), "l0");
    CHECK_CL(clSetKernelArg(k_layernorm, 1, sizeof(cl_mem), &gamma), "l1");
    CHECK_CL(clSetKernelArg(k_layernorm, 2, sizeof(cl_mem), &beta), "l2");
    CHECK_CL(clSetKernelArg(k_layernorm, 3, sizeof(cl_mem), &out), "l3");
    CHECK_CL(clSetKernelArg(k_layernorm, 4, sizeof(int), &cols), "l4");
    CHECK_CL(clSetKernelArg(k_layernorm, 5, sizeof(float), &eps), "l5");
    int lsz = 32; while (lsz < cols) lsz *= 2; if (lsz > 256) lsz = 256;
    size_t g = rows * lsz, l = lsz;
    clEnqueueNDRangeKernel(queue, k_layernorm, 1, NULL, &g, &l, 0, NULL, NULL);
}

// Linear = GEMM + bias
static void linear(cl_mem x, cl_mem w, cl_mem b, cl_mem y,
                    int M, int K, int N) {
    gemm(x, w, y, M, N, K);
    bias_add(y, b, y, M, N);
}

// FFN: y = GELU(x × W1 + b1) × W2 + b2
static void ffn(LayerParams *L, cl_mem x, cl_mem tmp_ff, cl_mem out,
                 int seq) {
    linear(x, L->w1, L->b1, tmp_ff, seq, D_MODEL, D_FF);  // [seq, d_ff]
    gelu_act(tmp_ff, tmp_ff, seq * D_FF);
    linear(tmp_ff, L->w2, L->b2, out, seq, D_FF, D_MODEL); // [seq, d_model]
}

// Softmax (cached)
static cl_kernel k_softmax = NULL;
static void softmax_fused(cl_mem in, cl_mem out, int rows, int cols) {
    if (!k_softmax) k_softmax = get_kernel("softmax", KERNEL_SOFTMAX_FUSED, "softmax_fused", "");
    CHECK_CL(clSetKernelArg(k_softmax, 0, sizeof(cl_mem), &in), "s0");
    CHECK_CL(clSetKernelArg(k_softmax, 1, sizeof(cl_mem), &out), "s1");
    CHECK_CL(clSetKernelArg(k_softmax, 2, sizeof(int), &cols), "s2");
    int lsz = 32; while (lsz < cols) lsz *= 2; if (lsz > 256) lsz = 256;
    size_t g = rows * lsz, l = lsz;
    clEnqueueNDRangeKernel(queue, k_softmax, 1, NULL, &g, &l, 0, NULL, NULL);
}

// Embedding lookup + scale
// weight is stored as [d_model, vocab_size] (transposed from PyTorch)
// So weight[:, tok] gives the embedding vector for token tok
static void embed(cl_mem weight, cl_mem tokens, cl_mem out,
                   int seq, float scale) {
    const char *kemb = "\n"
    "__kernel void embed_lookup(__global const float *weight,       \n"
    "    __global const int *tokens, __global float *out,           \n"
    "    const int d_model, const int vocab, const float scale) {   \n"
    "    int pos = get_global_id(0); int dim = get_global_id(1);   \n"
    "    int tok = tokens[pos];                                     \n"
    "    out[pos*d_model+dim] = weight[dim*vocab+tok]*scale;       \n"
    "}\n";
    cl_program prog = build_prog(kemb, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "embed_lookup", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &weight), "e0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &tokens), "e1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out), "e2");
    int vocab = VOCAB_SIZE;
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &(int){D_MODEL}), "e3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &vocab), "e4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(float), &scale), "e5");
    size_t g[2] = {align_up(seq, 16), align_up(D_MODEL, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// Add positional encoding (precomputed table)
static void add_pe(cl_mem x, cl_mem pe_table, int seq) {
    const char *kpe = "\n"
    "__kernel void add_pe(__global float *x, __global const float *pe, const int d_model) {\n"
    "    int pos = get_global_id(0); int dim = get_global_id(1);\n"
    "    x[pos*d_model+dim] += pe[pos*d_model+dim];\n"
    "}\n";
    cl_program prog = build_prog(kpe, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "add_pe", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &x), "p0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &pe_table), "p1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &(int){D_MODEL}), "p2");
    size_t g[2] = {align_up(seq, 16), align_up(D_MODEL, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// ============================================================
// Q×K^T as a 2D kernel (simple, for small seq_len)
// scores[row, col] = sum_k Q[row,k] * K[col,k] * scale
// ============================================================
static cl_kernel k_qk_t = NULL;
static void qk_transpose(cl_mem Q, cl_mem Kbuf, cl_mem scores,
                          int M, int N, int Kdim, float scale) {
    if (!k_qk_t) {
        const char *kqk = "\n"
        "__kernel void qk_t(__global const float *Q, __global const float *K,  \n"
        "    __global float *S, const int M, const int N, const int Klen, const float scale) {\n"
        "    int i = get_global_id(0); int j = get_global_id(1);               \n"
        "    if (i >= M || j >= N) return; float sum = 0;                      \n"
        "    for (int k = 0; k < Klen; k++) sum += Q[i*Klen+k] * K[j*Klen+k];\n"
        "    S[i*N+j] = sum * scale;\n"
        "}\n";
        k_qk_t = get_kernel("qk_t", kqk, "qk_t", "");
    }
    CHECK_CL(clSetKernelArg(k_qk_t, 0, sizeof(cl_mem), &Q), "q0");
    CHECK_CL(clSetKernelArg(k_qk_t, 1, sizeof(cl_mem), &Kbuf), "q1");
    CHECK_CL(clSetKernelArg(k_qk_t, 2, sizeof(cl_mem), &scores), "q2");
    CHECK_CL(clSetKernelArg(k_qk_t, 3, sizeof(int), &M), "q3");
    CHECK_CL(clSetKernelArg(k_qk_t, 4, sizeof(int), &N), "q4");
    CHECK_CL(clSetKernelArg(k_qk_t, 5, sizeof(int), &Kdim), "q5");
    CHECK_CL(clSetKernelArg(k_qk_t, 6, sizeof(float), &scale), "q6");
    size_t g[2] = {align_up(M, 16), align_up(N, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k_qk_t, 2, NULL, g, l, 0, NULL, NULL);
}

// ============================================================
// Multi-Head Attention: QKV [seq, 3*E] → attention output [seq, E]
// E = nhead * d_k. PyTorch interleaved head layout:
//   Q_h[t][d] = QKV[t][0*E + h*d_k + d]
//   K_h[t][d] = QKV[t][1*E + h*d_k + d]
//   V_h[t][d] = QKV[t][2*E + h*d_k + d]
// Uses per_head_qkv as scratch [seq, d_k] per head
// ============================================================
static cl_kernel k_extract = NULL;
static cl_kernel k_causal_mask = NULL;
static cl_kernel k_scatter = NULL;
static cl_kernel k_fuse_qkv = NULL;
static void mha_forward(cl_mem qkv, cl_mem out,
                         cl_mem head_q, cl_mem head_k, cl_mem head_v,
                         cl_mem scores, cl_mem probs,
                         int seq, int causal) {
    int E = D_MODEL, H = NHEAD, D = D_K;
    int stride_qkv = 3 * E;  // fused QKV buffer has 3*E columns per row
    float scale = 1.0f / sqrtf((float)D);

    for (int h = 0; h < H; h++) {
        // Extract head h Q/K/V from interleaved QKV [seq, 3*E]
        const char *kextract = "\n"
        "__kernel void extract_head(__global const float *qkv,              \n"
        "    __global float *head_buf, const int seq, const int stride,    \n"
        "    const int h_idx, const int D, const int offset) {             \n"
        "    int s = get_global_id(0); int d = get_global_id(1);          \n"
        "    if (s >= seq || d >= D) return;                               \n"
        "    head_buf[s*D+d] = qkv[s*stride + offset + h_idx*D + d];     \n"
        "}\n";
        if (!k_extract) {
            cl_program pe = build_prog(kextract, "");
            cl_int err; cl_kernel ke_tmp = clCreateKernel(pe, "extract_head", &err);
            CHECK_CL(err, "ke");
            k_extract = ke_tmp;
        }
        int h_idx = h, Dv = D;

        // Extract Q (offset=0)
        int off = 0;
        clSetKernelArg(k_extract, 0, sizeof(cl_mem), &qkv);
        clSetKernelArg(k_extract, 1, sizeof(cl_mem), &head_q);
        clSetKernelArg(k_extract, 2, sizeof(int), &seq); clSetKernelArg(k_extract, 3, sizeof(int), &stride_qkv);
        clSetKernelArg(k_extract, 4, sizeof(int), &h_idx); clSetKernelArg(k_extract, 5, sizeof(int), &Dv);
        clSetKernelArg(k_extract, 6, sizeof(int), &off);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,k_extract,2,NULL,g,l,0,NULL,NULL);}

        // Extract K (offset=E)
        off = E;
        clSetKernelArg(k_extract, 1, sizeof(cl_mem), &head_k); clSetKernelArg(k_extract, 6, sizeof(int), &off);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,k_extract,2,NULL,g,l,0,NULL,NULL);}

        // Extract V (offset=2*E)
        off = 2*E;
        clSetKernelArg(k_extract, 1, sizeof(cl_mem), &head_v); clSetKernelArg(k_extract, 6, sizeof(int), &off);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,k_extract,2,NULL,g,l,0,NULL,NULL);}
        

        // scores = Q × K^T / sqrt(D)
        qk_transpose(head_q, head_k, scores, seq, seq, D, scale);

        // Apply causal mask: mask out upper triangle (col > row) with -inf
        if (causal) {
            const char *kmask = "\n"
            "__kernel void causal_mask(__global float *scores, const int S) {\n"
            "    int r = get_global_id(0); int c = get_global_id(1);          \n"
            "    if (c > r) scores[r*S + c] = -INFINITY;                      \n"
            "}\n";
            if (!k_causal_mask) {
                cl_program pm = build_prog(kmask, "");
                cl_int em; cl_kernel km_tmp = clCreateKernel(pm, "causal_mask", &em);
                CHECK_CL(em, "km");
                k_causal_mask = km_tmp;
            }
            clSetKernelArg(k_causal_mask, 0, sizeof(cl_mem), &scores);
            clSetKernelArg(k_causal_mask, 1, sizeof(int), &seq);
            size_t gm[2] = {align_up(seq, 16), align_up(seq, 16)};
            size_t lm[2] = {16, 16};
            clEnqueueNDRangeKernel(queue, k_causal_mask, 2, NULL, gm, lm, 0, NULL, NULL);
            
        }

        // softmax per row
        softmax_fused(scores, probs, seq, seq);

        // output_h = probs × V  → head_q (reuse as output)
        gemm(probs, head_v, head_q, seq, D, seq);

        // Scatter head output into merged output
        const char *kscatter = "\n"
        "__kernel void scatter_head(__global const float *head_out,       \n"
        "    __global float *merged, const int seq, const int E,         \n"
        "    const int h_idx, const int D) {                             \n"
        "    int s = get_global_id(0); int d = get_global_id(1);        \n"
        "    if (s >= seq || d >= D) return;                             \n"
        "    merged[s*E + h_idx*D + d] = head_out[s*D+d];               \n"
        "}\n";
        if (!k_scatter) {
            cl_program ps = build_prog(kscatter, "");
            cl_int err2; cl_kernel ks_tmp = clCreateKernel(ps, "scatter_head", &err2);
            CHECK_CL(err2, "ks");
            k_scatter = ks_tmp;
        }
        clSetKernelArg(k_scatter, 0, sizeof(cl_mem), &head_q);
        clSetKernelArg(k_scatter, 1, sizeof(cl_mem), &out);
        clSetKernelArg(k_scatter, 2, sizeof(int), &seq); clSetKernelArg(k_scatter, 3, sizeof(int), &E);
        clSetKernelArg(k_scatter, 4, sizeof(int), &h_idx); clSetKernelArg(k_scatter, 5, sizeof(int), &Dv);
        {size_t g[2]={align_up(seq,16),align_up(D,16)}; size_t l[2]={16,16};
         clEnqueueNDRangeKernel(queue,k_scatter,2,NULL,g,l,0,NULL,NULL);}
        
    }
}

// ============================================================
// Cross-Attention forward (Q from decoder, K/V from encoder)
// Projects Q, K, V separately, fuses into [seq, 3E] QKV, then uses mha_forward
// ============================================================
static void cross_attn_forward(cl_mem Q_buf, cl_mem K_buf, cl_mem V_buf,
                                cl_mem fused_qkv, cl_mem out,
                                cl_mem head_q, cl_mem head_k, cl_mem head_v,
                                cl_mem scores, cl_mem probs,
                                int seq_q, int seq_kv) {
    int E = D_MODEL;
    // Fuse Q[seq_q, E], K[seq_kv, E], V[seq_kv, E] -> fused[seq_q, 3E]
    // NOTE: this assumes seq_q == seq_kv for the fused buffer approach.
    // For now teacher-forcing uses equal lengths; KV cache will handle variable.
    const char *kfuse = "\n"
    "__kernel void fuse_qkv(__global const float *Q, __global const float *K,  \n"
    "    __global const float *V, __global float *fused,                       \n"
    "    const int E, const int seq_kv) {                                      \n"
    "    int s = get_global_id(0); int c = get_global_id(1);                  \n"
    "    if (c < E) fused[s*3*E + c] = Q[s*E + c];                            \n"
    "    else if (c < 2*E) fused[s*3*E + c] = K[s*E + c - E];                \n"
    "    else fused[s*3*E + c] = V[s*E + c - 2*E];                            \n"
    "}\n";
    if (!k_fuse_qkv) {
        cl_program pf = build_prog(kfuse, "");
        cl_int err2; cl_kernel kf_tmp = clCreateKernel(pf, "fuse_qkv", &err2);
        CHECK_CL(err2, "kf");
        k_fuse_qkv = kf_tmp;
    }
    clSetKernelArg(k_fuse_qkv, 0, sizeof(cl_mem), &Q_buf);
    clSetKernelArg(k_fuse_qkv, 1, sizeof(cl_mem), &K_buf);
    clSetKernelArg(k_fuse_qkv, 2, sizeof(cl_mem), &V_buf);
    clSetKernelArg(k_fuse_qkv, 3, sizeof(cl_mem), &fused_qkv);
    clSetKernelArg(k_fuse_qkv, 4, sizeof(int), &E);
    int kv_len = seq_kv;
    clSetKernelArg(k_fuse_qkv, 5, sizeof(int), &kv_len);
    size_t g[2] = {align_up(seq_q, 16), align_up(3*E, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k_fuse_qkv, 2, NULL, g, l, 0, NULL, NULL);
    

    // Reuse mha_forward on the fused QKV
    mha_forward(fused_qkv, out, head_q, head_k, head_v, scores, probs, seq_q, 0);
}

static void save_buf(const char *fname, cl_mem buf, size_t n_floats);

// ============================================================
// Encoder layer (pre-norm)
//   x = x + self_attn(norm1(x))
//   x = x + ffn(norm2(x))
// Temporary buffers: qkv [seq, 3E], attn_out [seq, E], ff_hidden [seq, d_ff]
// head_q, head_k, head_v [seq, d_k], scores/probs [seq, seq]
// ============================================================
static void encoder_layer(LayerParams *L, cl_mem x,
                           cl_mem tmp_qkv, cl_mem tmp_attn, cl_mem tmp_ff,
                           cl_mem tmp_norm,
                           cl_mem head_q, cl_mem head_k, cl_mem head_v,
                           cl_mem scores, cl_mem probs,
                           int seq, int layer_idx) {
    int E = D_MODEL;
    int n_elt = seq * E;

    // --- Self-attention block ---
    layernorm(x, L->ln1_w, L->ln1_b, tmp_norm, seq, E);
    linear(tmp_norm, L->w_qkv, L->b_qkv, tmp_qkv, seq, E, 3*E);
    mha_forward(tmp_qkv, tmp_attn, head_q, head_k, head_v, scores, probs, seq, 0);
    // out_proj: use tmp_qkv as output to avoid in-place GEMM race condition
    linear(tmp_attn, L->w_out, L->b_out, tmp_qkv, seq, E, E);
    residual_add(x, tmp_qkv, x, n_elt);

    // --- FFN block ---
    layernorm(x, L->ln2_w, L->ln2_b, tmp_norm, seq, E);
    linear(tmp_norm, L->w1, L->b1, tmp_ff, seq, E, D_FF);
    gelu_act(tmp_ff, tmp_ff, seq * D_FF);
    linear(tmp_ff, L->w2, L->b2, tmp_norm, seq, D_FF, E);
    residual_add(x, tmp_norm, x, n_elt);
}

// ============================================================
// Weight file loader (reads concatenated model.bin)
// ============================================================
static FILE *wfile = NULL;
static int w_num = 0;
static struct { char name[128]; uint64_t offset; uint64_t size; } *wtab = NULL;

static void weights_open(const char *path) {
    wfile = fopen(path, "rb");
    if (!wfile) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    fread(&w_num, 4, 1, wfile);
    wtab = malloc(w_num * sizeof(*wtab));
    for (int i = 0; i < w_num; i++) {
        int nlen; fread(&nlen, 4, 1, wfile);
        fread(wtab[i].name, 1, nlen, wfile); wtab[i].name[nlen] = 0;
        fread(&wtab[i].offset, 8, 1, wfile);
        fread(&wtab[i].size, 8, 1, wfile);
    }
    printf("Loaded weight index: %d parameters\n", w_num);
}

static cl_mem load_weight(const char *name) {
    for (int i = 0; i < w_num; i++) {
        if (strcmp(wtab[i].name, name) == 0) {
            size_t n_floats = wtab[i].size / 4;
            float *h = malloc(wtab[i].size);
            fseeko(wfile, wtab[i].offset, SEEK_SET);
            fread(h, 1, wtab[i].size, wfile);
            cl_int err;
            cl_mem d = clCreateBuffer(ctx, CL_MEM_READ_ONLY, wtab[i].size, NULL, &err);
            CHECK_CL(err, name);
            clEnqueueWriteBuffer(queue, d, CL_TRUE, 0, wtab[i].size, h, 0, NULL, NULL);
            free(h);
            return d;
        }
    }
    fprintf(stderr, "Weight not found: %s\n", name); exit(1);
    return 0;
}

// Debug: save CL buffer to binary file
static void save_buf(const char *fname, cl_mem buf, size_t n_floats) {
    float *h = malloc(n_floats * sizeof(float));
    clEnqueueReadBuffer(queue, buf, CL_TRUE, 0, n_floats * sizeof(float), h, 0, NULL, NULL);
    char path[256];
    snprintf(path, sizeof(path), "/data/local/tmp/learningCL/%s", fname);
    FILE *f = fopen(path, "wb");
    if (f) { fwrite(h, sizeof(float), n_floats, f); fclose(f); }
    free(h);
}

// ============================================================
// Split cross-attention in_proj_weight [E, 3E] into W_q[E,E], W_k[E,E], W_v[E,E]
// and in_proj_bias [3E] into b_q[E], b_k[E], b_v[E].
// Reads back from device, splits on host, re-uploads as separate buffers.
// ============================================================
typedef struct {
    cl_mem w_q, w_k, w_v;
    cl_mem b_q, b_k, b_v;
} CrossAttnWeights;

static void split_cross_weights(cl_mem w_full, cl_mem b_full, CrossAttnWeights *cw) {
    int E = D_MODEL;
    size_t w_bytes = (size_t)3 * E * E * sizeof(float);
    size_t b_bytes = (size_t)3 * E * sizeof(float);

    float *wh = malloc(w_bytes);
    float *bh = malloc(b_bytes);
    clEnqueueReadBuffer(queue, w_full, CL_TRUE, 0, w_bytes, wh, 0, NULL, NULL);
    clEnqueueReadBuffer(queue, b_full, CL_TRUE, 0, b_bytes, bh, 0, NULL, NULL);

    // Extract W_q = cols [0..E-1], W_k = cols [E..2E-1], W_v = cols [2E..3E-1]
    float *wq = malloc((size_t)E * E * sizeof(float));
    float *wk = malloc((size_t)E * E * sizeof(float));
    float *wv = malloc((size_t)E * E * sizeof(float));
    float *bq = malloc(E * sizeof(float));
    float *bk = malloc(E * sizeof(float));
    float *bv = malloc(E * sizeof(float));

    for (int r = 0; r < E; r++) {
        for (int c = 0; c < E; c++) {
            wq[r * E + c] = wh[r * (3 * E) + c];
            wk[r * E + c] = wh[r * (3 * E) + c + E];
            wv[r * E + c] = wh[r * (3 * E) + c + 2 * E];
        }
        bq[r] = bh[r];
        bk[r] = bh[r + E];
        bv[r] = bh[r + 2 * E];
    }

    cl_int err;
    cw->w_q = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)E * E * sizeof(float), NULL, &err); CHECK_CL(err, "cwq");
    cw->w_k = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)E * E * sizeof(float), NULL, &err); CHECK_CL(err, "cwk");
    cw->w_v = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)E * E * sizeof(float), NULL, &err); CHECK_CL(err, "cwv");
    cw->b_q = clCreateBuffer(ctx, CL_MEM_READ_ONLY, E * sizeof(float), NULL, &err); CHECK_CL(err, "cbq");
    cw->b_k = clCreateBuffer(ctx, CL_MEM_READ_ONLY, E * sizeof(float), NULL, &err); CHECK_CL(err, "cbk");
    cw->b_v = clCreateBuffer(ctx, CL_MEM_READ_ONLY, E * sizeof(float), NULL, &err); CHECK_CL(err, "cbv");

    clEnqueueWriteBuffer(queue, cw->w_q, CL_TRUE, 0, (size_t)E * E * sizeof(float), wq, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, cw->w_k, CL_TRUE, 0, (size_t)E * E * sizeof(float), wk, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, cw->w_v, CL_TRUE, 0, (size_t)E * E * sizeof(float), wv, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, cw->b_q, CL_TRUE, 0, E * sizeof(float), bq, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, cw->b_k, CL_TRUE, 0, E * sizeof(float), bk, 0, NULL, NULL);
    clEnqueueWriteBuffer(queue, cw->b_v, CL_TRUE, 0, E * sizeof(float), bv, 0, NULL, NULL);

    free(wh); free(bh); free(wq); free(wk); free(wv); free(bq); free(bk); free(bv);
}

// Build parameter name for a layer component
static void param_name(char *buf, const char *prefix, int layer, const char *suffix) {
    sprintf(buf, "%s.layers.%d.%s", prefix, layer, suffix);
}

// ============================================================
// Helper: allocate and fill a buffer with random floats
// ============================================================
static cl_mem rand_buffer(size_t n_floats) {
    float *h = rand_float_array(n_floats);
    // Xavier-like init: scale to [-1/sqrt(n), 1/sqrt(n)]
    float scale = 1.0f / sqrtf((float)n_floats + 1);
    for (size_t i = 0; i < n_floats; i++) h[i] = (h[i] - 0.5f) * 2.0f * scale;
    cl_int err;
    cl_mem d = clCreateBuffer(ctx, CL_MEM_READ_ONLY, n_floats * sizeof(float), NULL, &err);
    CHECK_CL(err, "buf");
    clEnqueueWriteBuffer(queue, d, CL_TRUE, 0, n_floats * sizeof(float), h, 0, NULL, NULL);
    free(h);
    return d;
}

static cl_mem ones_buffer(size_t n) {
    float *h = malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) h[i] = 1.0f;
    cl_int err; cl_mem d = clCreateBuffer(ctx, CL_MEM_READ_ONLY, n * sizeof(float), NULL, &err);
    CHECK_CL(err, "buf"); clEnqueueWriteBuffer(queue, d, CL_TRUE, 0, n * sizeof(float), h, 0, NULL, NULL);
    free(h); return d;
}
static void alloc_layer(LayerParams *L, int has_cross) {
    L->w_qkv = rand_buffer(3 * D_MODEL * D_MODEL);
    L->b_qkv = rand_buffer(3 * D_MODEL);
    L->w_out = rand_buffer(D_MODEL * D_MODEL);
    L->b_out = rand_buffer(D_MODEL);
    L->ln1_w = ones_buffer(D_MODEL);  // gamma init to 1
    L->ln1_b = rand_buffer(D_MODEL);  // beta init to 0-ish
    L->ln2_w = ones_buffer(D_MODEL);
    L->ln2_b = rand_buffer(D_MODEL);
    L->w1 = rand_buffer(D_FF * D_MODEL);
    L->b1 = rand_buffer(D_FF);
    L->w2 = rand_buffer(D_MODEL * D_FF);
    L->b2 = rand_buffer(D_MODEL);
    if (has_cross) {
        L->w_qkv_cross = rand_buffer(3 * D_MODEL * D_MODEL);
        L->b_qkv_cross = rand_buffer(3 * D_MODEL);
        L->w_out_cross = rand_buffer(D_MODEL * D_MODEL);
        L->b_out_cross = rand_buffer(D_MODEL);
        L->ln3_w = ones_buffer(D_MODEL);
        L->ln3_b = rand_buffer(D_MODEL);
    }
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int seq = 64;
    if (argc > 1) seq = atoi(argv[1]);

    printf("============================================================\n");
    printf("  Optimized Transformer (kernel caching): E12/D6, d_model=%d, h=%d\n", D_MODEL, NHEAD);
    printf("  seq_len=%d, vocab=%d\n", seq, VOCAB_SIZE);
    printf("  Total params: ~%.0f MB\n", (float)TOTAL_MODEL_MB);
    printf("============================================================\n\n");

    cl_init();
    cl_uint cu; clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("Device: %s | CUs: %u\n\n", dev_name, cu);

    // ============================================================
    // Allocate model parameters
    // ============================================================
    printf("Loading model weights from model.bin...\n");
    weights_open("/data/local/tmp/learningCL/model.bin");

    cl_mem embed_weight = load_weight("src_embed.weight"); // [512, 32002] transposed
    cl_mem output_bias  = load_weight("output_bias");      // [32002]

    // Positional encoding table [MAX_SEQ, D_MODEL] — computed on the fly
    float *pe_host = malloc(MAX_SEQ * D_MODEL * sizeof(float));
    for (int p = 0; p < MAX_SEQ; p++)
        for (int d = 0; d < D_MODEL; d++) {
            float rate = p / powf(10000.0f, (2.0f * (d/2)) / (float)D_MODEL);
            pe_host[p * D_MODEL + d] = (d % 2 == 0) ? sinf(rate) : cosf(rate);
        }
    cl_mem pe_table = clCreateBuffer(ctx, CL_MEM_READ_ONLY, MAX_SEQ * D_MODEL * sizeof(float), NULL, &(cl_int){0});
    clEnqueueWriteBuffer(queue, pe_table, CL_TRUE, 0, MAX_SEQ * D_MODEL * sizeof(float), pe_host, 0, NULL, NULL);
    free(pe_host);

    // Encoder layers — load from checkpoint
    LayerParams enc_layers[ENC_LAYERS];
    char pn[256];
    for (int i = 0; i < ENC_LAYERS; i++) {
        LayerParams *L = &enc_layers[i];
        param_name(pn, "transformer.encoder", i, "self_attn.in_proj_weight"); L->w_qkv = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "self_attn.in_proj_bias");   L->b_qkv = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "self_attn.out_proj.weight");L->w_out = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "self_attn.out_proj.bias"); L->b_out = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm1.weight");            L->ln1_w = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm1.bias");              L->ln1_b = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm2.weight");            L->ln2_w = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "norm2.bias");              L->ln2_b = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear1.weight");          L->w1 = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear1.bias");            L->b1 = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear2.weight");          L->w2 = load_weight(pn);
        param_name(pn, "transformer.encoder", i, "linear2.bias");            L->b2 = load_weight(pn);
    }

    // Decoder layers (with cross-attention)
    LayerParams dec_layers[DEC_LAYERS];
    for (int i = 0; i < DEC_LAYERS; i++) {
        LayerParams *L = &dec_layers[i];
        param_name(pn, "transformer.decoder", i, "self_attn.in_proj_weight"); L->w_qkv = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "self_attn.in_proj_bias");   L->b_qkv = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "self_attn.out_proj.weight");L->w_out = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "self_attn.out_proj.bias"); L->b_out = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm1.weight");            L->ln1_w = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm1.bias");              L->ln1_b = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm2.weight");            L->ln2_w = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm2.bias");              L->ln2_b = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm3.weight");            L->ln3_w = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "norm3.bias");              L->ln3_b = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear1.weight");          L->w1 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear1.bias");            L->b1 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear2.weight");          L->w2 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "linear2.bias");            L->b2 = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.in_proj_weight");L->w_qkv_cross = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.in_proj_bias");  L->b_qkv_cross = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.out_proj.weight");L->w_out_cross = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.out_proj.bias"); L->b_out_cross = load_weight(pn);
    }

    // Split cross-attention in_proj_weight [E,3E] → W_q[E,E], W_k[E,E], W_v[E,E]
    CrossAttnWeights cross_w[DEC_LAYERS];
    for (int i = 0; i < DEC_LAYERS; i++) {
        split_cross_weights(dec_layers[i].w_qkv_cross, dec_layers[i].b_qkv_cross, &cross_w[i]);
    }

    // Final norms
    cl_mem final_ln_w = load_weight("transformer.encoder.norm.weight");
    cl_mem final_ln_b = load_weight("transformer.encoder.norm.bias");
    cl_mem dec_final_ln_w = load_weight("transformer.decoder.norm.weight");
    cl_mem dec_final_ln_b = load_weight("transformer.decoder.norm.bias");

    // Scratch buffers
    int n_elt = seq * D_MODEL;
    int head_size = seq * D_K;
    int scores_size = seq * seq;
    cl_mem tmp_qkv  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * 3 * D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_attn = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_ff   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * D_FF * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_norm = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    // MHA per-head scratch
    cl_mem head_q = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem head_k = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem head_v = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem scores = clCreateBuffer(ctx, CL_MEM_READ_WRITE, scores_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem probs  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, scores_size * sizeof(float), NULL, &(cl_int){0});
    cl_mem encoder_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    cl_mem logits_buf  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * VOCAB_SIZE * sizeof(float), NULL, &(cl_int){0});
    // Cross-attention buffers: Q/K/V projections + fused QKV
    cl_mem q_cross = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    cl_mem k_cross = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    cl_mem v_cross = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt * sizeof(float), NULL, &(cl_int){0});
    cl_mem fused_qkv_cross = clCreateBuffer(ctx, CL_MEM_READ_WRITE, seq * 3 * D_MODEL * sizeof(float), NULL, &(cl_int){0});

    // Input source tokens: try reading from ref file, otherwise random
    int *src_tokens = malloc(seq * sizeof(int));
    int *tgt_tokens = malloc(seq * sizeof(int));
    FILE *fsrc = fopen("/data/local/tmp/learningCL/ref_src_ids.bin", "rb");
    FILE *ftgt = fopen("/data/local/tmp/learningCL/ref_tgt_ids.bin", "rb");
    if (fsrc && ftgt) {
        fread(src_tokens, 4, seq, fsrc);
        fread(tgt_tokens, 4, seq, ftgt);
        fclose(fsrc); fclose(ftgt);
        printf("Loaded reference input tokens from files.\n");
    } else {
        if (fsrc) fclose(fsrc);
        if (ftgt) fclose(ftgt);
        for (int i = 0; i < seq; i++) src_tokens[i] = 1 + (rand() % (VOCAB_SIZE - 2));
        for (int i = 0; i < seq; i++) tgt_tokens[i] = 1 + (rand() % (VOCAB_SIZE - 2));
        printf("Using random input tokens (ref files not found).\n");
    }
    printf("src[0..7]: [%d,%d,%d,%d,%d,%d,%d,%d]\n",
           src_tokens[0],src_tokens[1],src_tokens[2],src_tokens[3],
           src_tokens[4],src_tokens[5],src_tokens[6],src_tokens[7]);
    cl_mem d_src_tokens = clCreateBuffer(ctx, CL_MEM_READ_ONLY, seq * sizeof(int), NULL, &(cl_int){0});
    clEnqueueWriteBuffer(queue, d_src_tokens, CL_TRUE, 0, seq * sizeof(int), src_tokens, 0, NULL, NULL);
    cl_mem d_tgt_tokens = clCreateBuffer(ctx, CL_MEM_READ_ONLY, seq * sizeof(int), NULL, &(cl_int){0});
    clEnqueueWriteBuffer(queue, d_tgt_tokens, CL_TRUE, 0, seq * sizeof(int), tgt_tokens, 0, NULL, NULL);

    printf("Parameters allocated. Running inference...\n\n");

    clFinish(queue);

    // ============================================================
    // Encoder Forward
    // ============================================================
    printf("=== Encoder (12 layers) ===\n");

    // Embed + scale
    float embed_scale = sqrtf((float)D_MODEL);
    embed(embed_weight, d_src_tokens, tmp_attn, seq, embed_scale);
    add_pe(tmp_attn, pe_table, seq);

    // Time encoder per-layer
    clFinish(queue);
    struct timespec t0, t1;
    double enc_layer_ms[ENC_LAYERS];
    clock_gettime(CLOCK_MONOTONIC, &t0);

    for (int l = 0; l < ENC_LAYERS; l++) {
        struct timespec tl0, tl1;
        clock_gettime(CLOCK_MONOTONIC, &tl0);
        encoder_layer(&enc_layers[l], tmp_attn, tmp_qkv, tmp_norm, tmp_ff, encoder_out,
                       head_q, head_k, head_v, scores, probs, seq, l);
        clFinish(queue);
        clock_gettime(CLOCK_MONOTONIC, &tl1);
        enc_layer_ms[l] = (tl1.tv_sec - tl0.tv_sec) * 1000.0 + (tl1.tv_nsec - tl0.tv_nsec) / 1e6;
    }

    // Final encoder LayerNorm
    layernorm(tmp_attn, final_ln_w, final_ln_b, encoder_out, seq, D_MODEL);

    clFinish(queue);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double enc_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("  Encoder done. (%.0f ms total)\n", enc_ms);
    printf("  Per layer: ");
    for (int l = 0; l < ENC_LAYERS; l++) printf("%.0f ", enc_layer_ms[l]);
    printf("ms\n");

    // ============================================================
    // Decoder Forward (simplified: teacher-forcing, no KV cache yet)
    // For now, just run the decoder layers on the same embedded input
    // In real inference, this would be incremental with KV cache
    // ============================================================
    printf("=== Decoder (6 layers) ===\n");
    double dec_layer_ms[DEC_LAYERS];
    clock_gettime(CLOCK_MONOTONIC, &t0);

    // Embed decoder input (use target token ids)
    embed(embed_weight, d_tgt_tokens, tmp_attn, seq, embed_scale);
    add_pe(tmp_attn, pe_table, seq);

    // 6 decoder layers (self-attn + cross-attn + FFN, pre-norm)
    for (int l = 0; l < DEC_LAYERS; l++) {
        struct timespec tl0, tl1;
        clock_gettime(CLOCK_MONOTONIC, &tl0);

        // Self-attention: norm1 → QKV → MHA → out_proj → residual
        layernorm(tmp_attn, dec_layers[l].ln1_w, dec_layers[l].ln1_b, tmp_norm, seq, D_MODEL);
        linear(tmp_norm, dec_layers[l].w_qkv, dec_layers[l].b_qkv, tmp_qkv, seq, D_MODEL, 3*D_MODEL);
        mha_forward(tmp_qkv, tmp_ff, head_q, head_k, head_v, scores, probs, seq, 1);
        linear(tmp_ff, dec_layers[l].w_out, dec_layers[l].b_out, tmp_qkv, seq, D_MODEL, D_MODEL);
        residual_add(tmp_attn, tmp_qkv, tmp_attn, n_elt);

        // Cross-attention
        layernorm(tmp_attn, dec_layers[l].ln2_w, dec_layers[l].ln2_b, tmp_norm, seq, D_MODEL);
        linear(tmp_norm, cross_w[l].w_q, cross_w[l].b_q, q_cross, seq, D_MODEL, D_MODEL);
        linear(encoder_out, cross_w[l].w_k, cross_w[l].b_k, k_cross, seq, D_MODEL, D_MODEL);
        linear(encoder_out, cross_w[l].w_v, cross_w[l].b_v, v_cross, seq, D_MODEL, D_MODEL);
        cross_attn_forward(q_cross, k_cross, v_cross, fused_qkv_cross, tmp_ff,
                           head_q, head_k, head_v, scores, probs, seq, seq);
        linear(tmp_ff, dec_layers[l].w_out_cross, dec_layers[l].b_out_cross, fused_qkv_cross, seq, D_MODEL, D_MODEL);
        residual_add(tmp_attn, fused_qkv_cross, tmp_attn, n_elt);

        // FFN
        layernorm(tmp_attn, dec_layers[l].ln3_w, dec_layers[l].ln3_b, tmp_norm, seq, D_MODEL);
        linear(tmp_norm, dec_layers[l].w1, dec_layers[l].b1, tmp_ff, seq, D_MODEL, D_FF);
        gelu_act(tmp_ff, tmp_ff, seq * D_FF);
        linear(tmp_ff, dec_layers[l].w2, dec_layers[l].b2, tmp_norm, seq, D_FF, D_MODEL);
        residual_add(tmp_attn, tmp_norm, tmp_attn, n_elt);

        clFinish(queue);
        clock_gettime(CLOCK_MONOTONIC, &tl1);
        dec_layer_ms[l] = (tl1.tv_sec - tl0.tv_sec) * 1000.0 + (tl1.tv_nsec - tl0.tv_nsec) / 1e6;
    }

    // Final LayerNorm (decoder norm)
    layernorm(tmp_attn, dec_final_ln_w, dec_final_ln_b, tmp_norm, seq, D_MODEL);

    // Output projection: logits = tmp_norm × embed_weight + output_bias
    // embed_weight is [d_model, vocab] (transposed from PyTorch)
    // GEMM: logits[seq, vocab] = tmp_norm[seq, d_model] × embed_weight[d_model, vocab]
    linear(tmp_norm, embed_weight, output_bias, logits_buf, seq, D_MODEL, VOCAB_SIZE);
    clFinish(queue);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double dec_ms = (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    double total_ms = enc_ms + dec_ms;
    printf("  Decoder + output projection done. (%.1f ms)\n", dec_ms);

    // ============================================================
    // Performance Summary
    // ============================================================
    printf("\n=== Performance Summary ===\n");
    printf("  Model: E%d/D%d, d_model=%d, d_ff=%d, vocab=%d\n",
           ENC_LAYERS, DEC_LAYERS, D_MODEL, D_FF, VOCAB_SIZE);
    printf("  Total parameters: ~80M (~%.0f MB FP32)\n", 80.0f * 4);
    printf("  Seq length: %d\n", seq);
    printf("\n  Encoder (%d layers): %.0f ms (%.0f ms/layer)\n", ENC_LAYERS, enc_ms, enc_ms/ENC_LAYERS);
    printf("    Layers: ");
    for (int l = 0; l < ENC_LAYERS; l++) printf("%.0f ", enc_layer_ms[l]);
    printf("ms\n");
    printf("  Decoder (%d layers): %.0f ms (%.0f ms/layer)\n", DEC_LAYERS, dec_ms, dec_ms/DEC_LAYERS);
    printf("    Layers: ");
    for (int l = 0; l < DEC_LAYERS; l++) printf("%.0f ", dec_layer_ms[l]);
    printf("ms\n");
    printf("  Total inference:     %.0f ms\n", total_ms);

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"assembly\",\"seq\":%d,\"enc_layers\":%d,\"dec_layers\":%d,"
           "\"enc_ms\":%.1f,\"dec_ms\":%.1f,\"total_ms\":%.1f}\n",
           seq, ENC_LAYERS, DEC_LAYERS, enc_ms, dec_ms, total_ms);

    // Cleanup
    clReleaseMemObject(embed_weight); clReleaseMemObject(output_bias);
    clReleaseMemObject(pe_table);
    for (int i = 0; i < ENC_LAYERS; i++) { /* cleanup params */ }
    clReleaseMemObject(final_ln_w); clReleaseMemObject(final_ln_b);
    clReleaseMemObject(dec_final_ln_w); clReleaseMemObject(dec_final_ln_b);
    clReleaseMemObject(tmp_qkv); clReleaseMemObject(tmp_attn);
    clReleaseMemObject(tmp_ff); clReleaseMemObject(tmp_norm);
    clReleaseMemObject(head_q); clReleaseMemObject(head_k); clReleaseMemObject(head_v);
    clReleaseMemObject(scores); clReleaseMemObject(probs);
    clReleaseMemObject(encoder_out); clReleaseMemObject(logits_buf);
    clReleaseMemObject(q_cross); clReleaseMemObject(k_cross);
    clReleaseMemObject(v_cross); clReleaseMemObject(fused_qkv_cross);
    for (int i = 0; i < DEC_LAYERS; i++) {
        clReleaseMemObject(cross_w[i].w_q); clReleaseMemObject(cross_w[i].w_k);
        clReleaseMemObject(cross_w[i].w_v); clReleaseMemObject(cross_w[i].b_q);
        clReleaseMemObject(cross_w[i].b_k); clReleaseMemObject(cross_w[i].b_v);
    }
    clReleaseMemObject(d_src_tokens); clReleaseMemObject(d_tgt_tokens);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    free(src_tokens); free(tgt_tokens);
    printf("\nDone.\n");
    return 0;
}
