// ============================================================
// Phase 3b: Incremental Decoding with KV Cache
//
// Greedy autoregressive decode with cached K,V per layer:
//   - Encoder: run once (same as 16_assembly)
//   - Decoder: one token per step, reuse past K/V
//   - Each step: Q from new token, attn against all cached K/V
//
// Usage: ./17_kv_cache [max_new_tokens]
// ============================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "transformer.h"
#include "transform_kernels.h"

#define CHECK_CL(e, m) do { \
    if (e != CL_SUCCESS) { fprintf(stderr, "ERROR %s: %d\n", m, e); exit(1); } \
} while(0)

// Model dimensions
#define VOCAB_SIZE   32002
#define D_MODEL      512
#define NHEAD        8
#define D_K          64
#define D_FF         2048
#define ENC_LAYERS   12
#define DEC_LAYERS   6
#define MAX_SEQ      256
#define PAD_IDX      0
#define BOS_ID       32000   // zh→en direction token
#define EOS_ID       2        // </s>

// Per-layer parameter bytes (same as 16_assembly)
#define MHA_PARAM_BYTES  ((size_t)(4*D_MODEL*D_MODEL + 4*D_MODEL) * 4)
#define FFN_PARAM_BYTES  ((size_t)(2*D_MODEL*D_FF + D_FF + D_MODEL) * 4)
#define NORM2_PARAM_BYTES ((size_t)(4*D_MODEL) * 4)
#define NORM3_PARAM_BYTES ((size_t)(6*D_MODEL) * 4)
#define ENC_LAYER_BYTES  (MHA_PARAM_BYTES + FFN_PARAM_BYTES + NORM2_PARAM_BYTES)
#define DEC_LAYER_BYTES  ((2*MHA_PARAM_BYTES) + FFN_PARAM_BYTES + NORM3_PARAM_BYTES)

typedef struct {
    cl_mem w_qkv, b_qkv;
    cl_mem w_out, b_out;
    cl_mem ln1_w, ln1_b;
    cl_mem ln2_w, ln2_b;
    cl_mem w1, b1, w2, b2;
    // Cross-attention
    cl_mem w_qkv_cross, b_qkv_cross;
    cl_mem w_out_cross, b_out_cross;
    cl_mem ln3_w, ln3_b;
} LayerParams;

typedef struct {
    cl_mem w_q, w_k, w_v;
    cl_mem b_q, b_k, b_v;
} CrossAttnWeights;

// KV Cache: per-head K and V buffers, grows by one row each step
typedef struct {
    cl_mem self_k;   // [nhead * max_len * d_k]
    cl_mem self_v;
    cl_mem cross_k;  // [nhead * src_len * d_k]
    cl_mem cross_v;
} LayerCache;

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

// ── GEMM (from 16_assembly) ──────────────────────────────────
static void gemm(cl_mem A, cl_mem B, cl_mem C, int M, int N, int K) {
    const char *src = KERNEL_GEMM_TILED;
    char opts[64]; snprintf(opts, sizeof(opts), "-DTILE_Y=8 -DTILE_K=8 -DTILE_X=8");
    cl_program prog = build_prog(src, opts);
    cl_int err; cl_kernel k = clCreateKernel(prog, "gemm_tiled", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &A), "a0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &B), "a1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &C), "a2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &M), "a3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &N), "a4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(int), &K), "a5");
    size_t g[2] = {align_up(M, 8), align_up(N, 8)};
    size_t l[2] = {8, 8};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// ── bias_add ─────────────────────────────────────────────────
static void bias_add(cl_mem in, cl_mem bias, cl_mem out, int rows, int cols) {
    const char *src = KERNEL_BIAS_ADD;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "bias_add", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "b0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &bias), "b1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out), "b2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &cols), "b3");
    int n = rows * cols;
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

static void linear(cl_mem x, cl_mem w, cl_mem b, cl_mem y, int M, int K, int N) {
    gemm(x, w, y, M, N, K);
    bias_add(y, b, y, M, N);
}

// ── GELU, residual, layernorm, softmax ───────────────────────
static void gelu_act(cl_mem in, cl_mem out, int n) {
    const char *kgelu = "\n"
    "__kernel void gelu(__global const float *in, __global float *out, const int n) {\n"
    "    int id = get_global_id(0); float x = in[id];\n"
    "    float c = 0.79788456f; float x3 = x*x*x;\n"
    "    float inner = c*(x+0.044715f*x3);\n"
    "    float e2 = exp(2.0f*inner); float tanh_v = (e2-1.0f)/(e2+1.0f);\n"
    "    out[id] = 0.5f*x*(1.0f+tanh_v);\n"
    "}\n";
    cl_program prog = build_prog(kgelu, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "gelu", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "g0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "g1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &n), "g2");
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

static void residual_add(cl_mem a, cl_mem b, cl_mem out, int n) {
    const char *src = KERNEL_RESIDUAL_ADD;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "residual_add", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &a), "r0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &b), "r1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &out), "r2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(int), &n), "r3");
    size_t g = align_up(n, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

static void layernorm(cl_mem in, cl_mem gamma, cl_mem beta, cl_mem out, int rows, int cols) {
    const char *src = KERNEL_LAYERNORM_FUSED;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "layernorm_fused", &err);
    CHECK_CL(err, "k");
    float eps = 1e-5f;
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "l0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &gamma), "l1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(cl_mem), &beta), "l2");
    CHECK_CL(clSetKernelArg(k, 3, sizeof(cl_mem), &out), "l3");
    CHECK_CL(clSetKernelArg(k, 4, sizeof(int), &cols), "l4");
    CHECK_CL(clSetKernelArg(k, 5, sizeof(float), &eps), "l5");
    int lsz = 32; while (lsz < cols) lsz *= 2; if (lsz > 256) lsz = 256;
    size_t g = rows * lsz, l = lsz;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

static void softmax_fused(cl_mem in, cl_mem out, int rows, int cols) {
    const char *src = KERNEL_SOFTMAX_FUSED;
    cl_program prog = build_prog(src, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "softmax_fused", &err);
    CHECK_CL(err, "k");
    CHECK_CL(clSetKernelArg(k, 0, sizeof(cl_mem), &in), "s0");
    CHECK_CL(clSetKernelArg(k, 1, sizeof(cl_mem), &out), "s1");
    CHECK_CL(clSetKernelArg(k, 2, sizeof(int), &cols), "s2");
    int lsz = 32; while (lsz < cols) lsz *= 2; if (lsz > 256) lsz = 256;
    size_t g = rows * lsz, l = lsz;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// ── Embedding + PE ───────────────────────────────────────────
static void embed(cl_mem weight, cl_mem tokens, cl_mem out, int seq, float scale) {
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
    clSetKernelArg(k, 0, sizeof(cl_mem), &weight);
    clSetKernelArg(k, 1, sizeof(cl_mem), &tokens);
    clSetKernelArg(k, 2, sizeof(cl_mem), &out);
    int d=D_MODEL, v=VOCAB_SIZE;
    clSetKernelArg(k, 3, sizeof(int), &d);
    clSetKernelArg(k, 4, sizeof(int), &v);
    clSetKernelArg(k, 5, sizeof(float), &scale);
    size_t g[2] = {align_up(seq, 16), align_up(D_MODEL, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

static void add_pe(cl_mem x, cl_mem pe_table, int seq) {
    const char *kpe = "\n"
    "__kernel void add_pe(__global float *x, __global const float *pe, const int d_model) {\n"
    "    int pos = get_global_id(0); int dim = get_global_id(1);\n"
    "    x[pos*d_model+dim] += pe[pos*d_model+dim];\n"
    "}\n";
    cl_program prog = build_prog(kpe, "");
    cl_int err; cl_kernel k = clCreateKernel(prog, "add_pe", &err);
    CHECK_CL(err, "k");
    clSetKernelArg(k, 0, sizeof(cl_mem), &x);
    clSetKernelArg(k, 1, sizeof(cl_mem), &pe_table);
    int d = D_MODEL;
    clSetKernelArg(k, 2, sizeof(int), &d);
    size_t g[2] = {align_up(seq, 16), align_up(D_MODEL, 16)};
    size_t l[2] = {16, 16};
    clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(prog);
}

// ── Weight loading ───────────────────────────────────────────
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

static void param_name(char *buf, const char *prefix, int layer, const char *suffix) {
    sprintf(buf, "%s.layers.%d.%s", prefix, layer, suffix);
}

// Load cross-attention weight and split on host side (avoids GPU readback)
static void load_cross_weights(const char *name_w, const char *name_b, CrossAttnWeights *cw) {
    int E = D_MODEL;
    // Find and load the full weight/bias from model.bin directly
    float *wh = NULL, *bh = NULL;
    for (int i = 0; i < w_num; i++) {
        if (strcmp(wtab[i].name, name_w) == 0) {
            wh = malloc(wtab[i].size);
            fseeko(wfile, wtab[i].offset, SEEK_SET);
            fread(wh, 1, wtab[i].size, wfile);
        }
        if (strcmp(wtab[i].name, name_b) == 0) {
            bh = malloc(wtab[i].size);
            fseeko(wfile, wtab[i].offset, SEEK_SET);
            fread(bh, 1, wtab[i].size, wfile);
        }
    }
    if (!wh || !bh) { fprintf(stderr, "Cross weight not found: %s\n", name_w); exit(1); }

    float *wq = malloc((size_t)E*E*4), *wk = malloc((size_t)E*E*4), *wv = malloc((size_t)E*E*4);
    float *bq = malloc(E*4), *bk = malloc(E*4), *bv = malloc(E*4);
    for (int r = 0; r < E; r++) {
        for (int c = 0; c < E; c++) {
            wq[r*E+c] = wh[r*(3*E)+c];
            wk[r*E+c] = wh[r*(3*E)+c+E];
            wv[r*E+c] = wh[r*(3*E)+c+2*E];
        }
        bq[r]=bh[r]; bk[r]=bh[r+E]; bv[r]=bh[r+2*E];
    }
    cl_int err;
    cw->w_q=clCreateBuffer(ctx,CL_MEM_READ_ONLY,(size_t)E*E*4,NULL,&err); CHECK_CL(err,"cwq");
    cw->w_k=clCreateBuffer(ctx,CL_MEM_READ_ONLY,(size_t)E*E*4,NULL,&err); CHECK_CL(err,"cwk");
    cw->w_v=clCreateBuffer(ctx,CL_MEM_READ_ONLY,(size_t)E*E*4,NULL,&err); CHECK_CL(err,"cwv");
    cw->b_q=clCreateBuffer(ctx,CL_MEM_READ_ONLY,E*4,NULL,&err); CHECK_CL(err,"cbq");
    cw->b_k=clCreateBuffer(ctx,CL_MEM_READ_ONLY,E*4,NULL,&err); CHECK_CL(err,"cbk");
    cw->b_v=clCreateBuffer(ctx,CL_MEM_READ_ONLY,E*4,NULL,&err); CHECK_CL(err,"cbv");
    clEnqueueWriteBuffer(queue,cw->w_q,CL_TRUE,0,(size_t)E*E*4,wq,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,cw->w_k,CL_TRUE,0,(size_t)E*E*4,wk,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,cw->w_v,CL_TRUE,0,(size_t)E*E*4,wv,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,cw->b_q,CL_TRUE,0,E*4,bq,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,cw->b_k,CL_TRUE,0,E*4,bk,0,NULL,NULL);
    clEnqueueWriteBuffer(queue,cw->b_v,CL_TRUE,0,E*4,bv,0,NULL,NULL);
    free(wh);free(bh);free(wq);free(wk);free(wv);free(bq);free(bk);free(bv);
}

// ============================================================
// Incremental MHA: Q from single new token, K/V from cache
// head_q: [d_k] (1 token), cache_k: [len, d_k], cache_v: [len, d_k]
// Returns output_h [d_k]
// ============================================================
static void incremental_mha_head(cl_mem head_q, cl_mem cache_k, cl_mem cache_v,
                                  cl_mem scores, cl_mem probs, cl_mem out_h,
                                  int cur_len, int h) {
    int D = D_K;
    float scale = 1.0f / sqrtf((float)D);

    // scores[0, cur_len] = Q[1,D] × K^T[cur_len,D]
    const char *kqk = "\n"
    "__kernel void qk_inc(__global const float *Q, __global const float *K,  \n"
    "    __global float *S, const int D, const int Klen, const float scale) {\n"
    "    int j = get_global_id(0); if (j >= Klen) return; float sum = 0;    \n"
    "    for (int d = 0; d < D; d++) sum += Q[d] * K[j*D+d];               \n"
    "    S[j] = sum * scale;\n"
    "}\n";
    cl_program pq = build_prog(kqk, "");
    cl_int err; cl_kernel kq = clCreateKernel(pq, "qk_inc", &err);
    CHECK_CL(err, "kq");
    clSetKernelArg(kq, 0, sizeof(cl_mem), &head_q);
    clSetKernelArg(kq, 1, sizeof(cl_mem), &cache_k);
    clSetKernelArg(kq, 2, sizeof(cl_mem), &scores);
    clSetKernelArg(kq, 3, sizeof(int), &D);
    clSetKernelArg(kq, 4, sizeof(int), &cur_len);
    clSetKernelArg(kq, 5, sizeof(float), &scale);
    size_t g = align_up(cur_len, 256), l = 256;
    clEnqueueNDRangeKernel(queue, kq, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(kq); clReleaseProgram(pq);

    // softmax over cur_len elements
    softmax_fused(scores, probs, 1, cur_len);

    // out_h[d] = sum_j probs[j] * V[j][d]  → [D]
    const char *kpv = "\n"
    "__kernel void attn_v_inc(__global const float *P, __global const float *V,\n"
    "    __global float *O, const int D, const int Klen) {\n"
    "    int d = get_global_id(0); if (d >= D) return; float sum = 0;\n"
    "    for (int j = 0; j < Klen; j++) sum += P[j] * V[j*D+d];\n"
    "    O[d] = sum;\n"
    "}\n";
    cl_program pv = build_prog(kpv, "");
    cl_kernel kv = clCreateKernel(pv, "attn_v_inc", &err);
    CHECK_CL(err, "kv");
    clSetKernelArg(kv, 0, sizeof(cl_mem), &probs);
    clSetKernelArg(kv, 1, sizeof(cl_mem), &cache_v);
    clSetKernelArg(kv, 2, sizeof(cl_mem), &out_h);
    clSetKernelArg(kv, 3, sizeof(int), &D);
    clSetKernelArg(kv, 4, sizeof(int), &cur_len);
    size_t gv = align_up(D, 256), lv = 256;
    clEnqueueNDRangeKernel(queue, kv, 1, NULL, &gv, &lv, 0, NULL, NULL);
    clReleaseKernel(kv); clReleaseProgram(pv);
}

// ============================================================
// Extract one head from a single-token buffer [1, E] → [D]
// head_buf[d] = qkv[offset_in_E + h*D + d]
// ============================================================
static void extract_head_single(cl_mem qkv, cl_mem head_buf, int h, int offset_in_E) {
    const char *kext = "\n"
    "__kernel void ext_head1(__global const float *qkv, __global float *head,\n"
    "    const int D, const int h_idx, const int off) {\n"
    "    int d = get_global_id(0); if (d >= D) return;\n"
    "    head[d] = qkv[off + h_idx*D + d];\n"
    "}\n";
    cl_program p = build_prog(kext, "");
    cl_int err; cl_kernel k = clCreateKernel(p, "ext_head1", &err);
    CHECK_CL(err, "k");
    int D = D_K;
    clSetKernelArg(k, 0, sizeof(cl_mem), &qkv);
    clSetKernelArg(k, 1, sizeof(cl_mem), &head_buf);
    clSetKernelArg(k, 2, sizeof(int), &D);
    clSetKernelArg(k, 3, sizeof(int), &h);
    clSetKernelArg(k, 4, sizeof(int), &offset_in_E);
    size_t g = align_up(D_K, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(p);
}

// ============================================================
// Scatter one head into merged output [E]
// merged[h*D + d] = head[d]
// ============================================================
static void scatter_head_single(cl_mem head, cl_mem merged, int h) {
    const char *ks = "\n"
    "__kernel void scat_head1(__global const float *head, __global float *merged,\n"
    "    const int D, const int h_idx) {\n"
    "    int d = get_global_id(0); if (d >= D) return;\n"
    "    merged[h_idx*D + d] = head[d];\n"
    "}\n";
    cl_program p = build_prog(ks, "");
    cl_int err; cl_kernel k = clCreateKernel(p, "scat_head1", &err);
    CHECK_CL(err, "k");
    int D = D_K;
    clSetKernelArg(k, 0, sizeof(cl_mem), &head);
    clSetKernelArg(k, 1, sizeof(cl_mem), &merged);
    clSetKernelArg(k, 2, sizeof(int), &D);
    clSetKernelArg(k, 3, sizeof(int), &h);
    size_t g = align_up(D_K, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(p);
}

// ============================================================
// Store K_h/V_h for one head into cache at position step_idx
// Cache layout: [nhead * max_len * d_k]
// ============================================================
static void cache_store(cl_mem src, cl_mem cache, int step_idx, int head_idx, int max_len) {
    int D = D_K;
    const char *kst = "\n"
    "__kernel void cache_store_kernel(__global const float *src,              \n"
    "    __global float *cache, const int D, const int step,                 \n"
    "    const int head_idx, const int stride) {                              \n"
    "    int d = get_global_id(0); if (d >= D) return;                      \n"
    "    cache[head_idx*stride + step*D + d] = src[d];                       \n"
    "}\n";
    cl_program p = build_prog(kst, "");
    cl_int err; cl_kernel k = clCreateKernel(p, "cache_store_kernel", &err);
    CHECK_CL(err, "k");
    int hd = head_idx, stride = max_len * D;
    clSetKernelArg(k, 0, sizeof(cl_mem), &src);
    clSetKernelArg(k, 1, sizeof(cl_mem), &cache);
    clSetKernelArg(k, 2, sizeof(int), &D);
    clSetKernelArg(k, 3, sizeof(int), &step_idx);
    clSetKernelArg(k, 4, sizeof(int), &hd);
    clSetKernelArg(k, 5, sizeof(int), &stride);
    size_t g = align_up(D_K, 256), l = 256;
    clEnqueueNDRangeKernel(queue, k, 1, NULL, &g, &l, 0, NULL, NULL);
    clReleaseKernel(k); clReleaseProgram(p);
}

// ============================================================
// Full MHA for a single new token (self-attention, incremental)
// x_norm: [1, E] (layernorm output)
// Returns in tmp_out: [1, E] attention output
// ============================================================
static void self_attn_incremental(LayerParams *L, cl_mem x_norm,
                                   cl_mem tmp_qkv, cl_mem tmp_attn,
                                   cl_mem head_q, cl_mem head_k, cl_mem head_v,
                                   cl_mem scores, cl_mem probs,
                                   LayerCache *cache, int step_idx) {
    int E = D_MODEL, H = NHEAD, D = D_K;
    int max_len = MAX_SEQ;

    // Project QKV for one token: [1, E] × [E, 3E] → [1, 3E]
    linear(x_norm, L->w_qkv, L->b_qkv, tmp_qkv, 1, E, 3*E);

    // Initialize merged output to zero
    const char *kzero = "\n"
    "__kernel void zero_buf(__global float *x, const int n) {\n"
    "    int i = get_global_id(0); if (i < n) x[i] = 0.0f;\n"
    "}\n";
    cl_program pz = build_prog(kzero, "");
    cl_int ez; cl_kernel kz = clCreateKernel(pz, "zero_buf", &ez);
    CHECK_CL(ez, "kz");
    clSetKernelArg(kz, 0, sizeof(cl_mem), &tmp_attn);
    int nelt = E;
    clSetKernelArg(kz, 1, sizeof(int), &nelt);
    size_t gz = align_up(E, 256), lz = 256;
    clEnqueueNDRangeKernel(queue, kz, 1, NULL, &gz, &lz, 0, NULL, NULL);
    clReleaseKernel(kz); clReleaseProgram(pz);

    int cur_len = step_idx + 1;

    for (int h = 0; h < H; h++) {
        // Extract Q_h, K_h, V_h from single-token QKV
        extract_head_single(tmp_qkv, head_q, h, 0);       // Q offset = 0
        extract_head_single(tmp_qkv, head_k, h, E);       // K offset = E
        extract_head_single(tmp_qkv, head_v, h, 2*E);     // V offset = 2E

        // Store K_h, V_h into cache at position step_idx (per-head layout)
        cache_store(head_k, cache->self_k, step_idx, h, max_len);
        cache_store(head_v, cache->self_v, step_idx, h, max_len);

        // Attention: Q_h against all cached K/V with per-head offset
        // head_h_offset = h * max_len * D  (per-head stride in flat cache)
        {
            int head_off = h * max_len * D;
            float scale = 1.0f / sqrtf((float)D);
            const char *kqk = "\n"
            "__kernel void qk_inc(__global const float *Q, __global const float *K,\n"
            "    __global float *S, const int D, const int Klen, const float sc,\n"
            "    const int h_off) {\n"
            "    int j = get_global_id(0); if (j >= Klen) return; float sum = 0;\n"
            "    for (int d = 0; d < D; d++) sum += Q[d] * K[h_off + j*D+d];\n"
            "    S[j] = sum * sc;\n"
            "}\n";
            cl_program pq = build_prog(kqk, "");
            cl_int eq; cl_kernel kq = clCreateKernel(pq, "qk_inc", &eq);
            CHECK_CL(eq, "kq");
            clSetKernelArg(kq, 0, sizeof(cl_mem), &head_q);
            clSetKernelArg(kq, 1, sizeof(cl_mem), &cache->self_k);
            clSetKernelArg(kq, 2, sizeof(cl_mem), &scores);
            clSetKernelArg(kq, 3, sizeof(int), &D);
            clSetKernelArg(kq, 4, sizeof(int), &cur_len);
            float sc = scale;
            clSetKernelArg(kq, 5, sizeof(float), &sc);
            clSetKernelArg(kq, 6, sizeof(int), &head_off);
            size_t gs = align_up(cur_len, 256), ls = 256;
            clEnqueueNDRangeKernel(queue, kq, 1, NULL, &gs, &ls, 0, NULL, NULL);
            clReleaseKernel(kq); clReleaseProgram(pq);
        }

        softmax_fused(scores, probs, 1, cur_len);

        {
            int head_off = h * max_len * D;
            const char *kpv = "\n"
            "__kernel void attn_v_inc(__global const float *P, __global const float *V,\n"
            "    __global float *O, const int D, const int Klen, const int h_off) {\n"
            "    int d = get_global_id(0); if (d >= D) return; float sum = 0;\n"
            "    for (int j = 0; j < Klen; j++) sum += P[j] * V[h_off + j*D+d];\n"
            "    O[d] = sum;\n"
            "}\n";
            cl_program pv = build_prog(kpv, "");
            cl_int ev; cl_kernel kv = clCreateKernel(pv, "attn_v_inc", &ev);
            CHECK_CL(ev, "kv");
            clSetKernelArg(kv, 0, sizeof(cl_mem), &probs);
            clSetKernelArg(kv, 1, sizeof(cl_mem), &cache->self_v);
            clSetKernelArg(kv, 2, sizeof(cl_mem), &head_q);
            clSetKernelArg(kv, 3, sizeof(int), &D);
            clSetKernelArg(kv, 4, sizeof(int), &cur_len);
            clSetKernelArg(kv, 5, sizeof(int), &head_off);
            size_t gv = align_up(D_K, 256), lv = 256;
            clEnqueueNDRangeKernel(queue, kv, 1, NULL, &gv, &lv, 0, NULL, NULL);
            clReleaseKernel(kv); clReleaseProgram(pv);
        }

        // Scatter into merged
        scatter_head_single(head_q, tmp_attn, h);
    }
}

// ============================================================
// Encoder MHA: standard multi-head attention for encoder (no causal mask)
// Compiles kernels once, works for any seq_len
// ============================================================
static void encoder_mha(cl_mem qkv, cl_mem out, int seq,
                         cl_mem head_q, cl_mem head_k, cl_mem head_v,
                         cl_mem scores, cl_mem probs) {
    int E = D_MODEL, H = NHEAD, D = D_K;
    int stride = 3 * E;
    float sc = 1.0f / sqrtf((float)D);

    for (int h = 0; h < H; h++) {
        const char *kext = "\n"
        "__kernel void ext_h(__global const float *qkv, __global float *head,\n"
        "    const int seq, const int stride, const int h_idx, const int D, const int off) {\n"
        "    int s=get_global_id(0); int d=get_global_id(1);\n"
        "    if(s>=seq||d>=D)return; head[s*D+d]=qkv[s*stride+off+h_idx*D+d];\n"
        "}\n";
        cl_program pe = build_prog(kext, "");
        cl_int ee; cl_kernel ke = clCreateKernel(pe, "ext_h", &ee); CHECK_CL(ee,"ke");
        int Dv=D_K;
        // Q
        int off=0;
        clSetKernelArg(ke,0,sizeof(cl_mem),&qkv); clSetKernelArg(ke,1,sizeof(cl_mem),&head_q);
        clSetKernelArg(ke,2,sizeof(int),&seq); clSetKernelArg(ke,3,sizeof(int),&stride);
        clSetKernelArg(ke,4,sizeof(int),&h); clSetKernelArg(ke,5,sizeof(int),&Dv); clSetKernelArg(ke,6,sizeof(int),&off);
        {size_t g2[2]={align_up(seq,16),align_up(D,16)}; size_t l2[2]={16,16}; clEnqueueNDRangeKernel(queue,ke,2,NULL,g2,l2,0,NULL,NULL);}
        // K
        off=E; clSetKernelArg(ke,1,sizeof(cl_mem),&head_k); clSetKernelArg(ke,6,sizeof(int),&off);
        {size_t g2[2]={align_up(seq,16),align_up(D,16)}; size_t l2[2]={16,16}; clEnqueueNDRangeKernel(queue,ke,2,NULL,g2,l2,0,NULL,NULL);}
        // V
        off=2*E; clSetKernelArg(ke,1,sizeof(cl_mem),&head_v); clSetKernelArg(ke,6,sizeof(int),&off);
        {size_t g2[2]={align_up(seq,16),align_up(D,16)}; size_t l2[2]={16,16}; clEnqueueNDRangeKernel(queue,ke,2,NULL,g2,l2,0,NULL,NULL);}
        clReleaseKernel(ke); clReleaseProgram(pe);

        // Q×K^T
        const char *kqk="\n""__kernel void qkt(__global const float *Q,__global const float *K,__global float *S,const int M,const int N,const int Kd,const float sc){\n"
        "    int i=get_global_id(0);int j=get_global_id(1);if(i>=M||j>=N)return;float sum=0;\n"
        "    for(int k=0;k<Kd;k++)sum+=Q[i*Kd+k]*K[j*Kd+k];S[i*N+j]=sum*sc;\n"
        "}\n";
        cl_program pq=build_prog(kqk,"");cl_int eq;cl_kernel kq=clCreateKernel(pq,"qkt",&eq);CHECK_CL(eq,"kq");
        clSetKernelArg(kq,0,sizeof(cl_mem),&head_q);clSetKernelArg(kq,1,sizeof(cl_mem),&head_k);clSetKernelArg(kq,2,sizeof(cl_mem),&scores);
        clSetKernelArg(kq,3,sizeof(int),&seq);clSetKernelArg(kq,4,sizeof(int),&seq);clSetKernelArg(kq,5,sizeof(int),&Dv);clSetKernelArg(kq,6,sizeof(float),&sc);
        {size_t g2[2]={align_up(seq,16),align_up(seq,16)};size_t l2[2]={16,16};clEnqueueNDRangeKernel(queue,kq,2,NULL,g2,l2,0,NULL,NULL);}
        clReleaseKernel(kq);clReleaseProgram(pq);

        // softmax
        softmax_fused(scores,probs,seq,seq);

        // ×V
        gemm(probs,head_v,head_q,seq,D,seq);

        // scatter
        const char *ks="\n""__kernel void scat(__global const float *h,__global float *m,const int seq,const int E2,const int h2,const int D2){\n"
        "    int s=get_global_id(0);int d=get_global_id(1);if(s>=seq||d>=D2)return;m[s*E2+h2*D2+d]=h[s*D2+d];\n"
        "}\n";
        cl_program ps=build_prog(ks,"");cl_int es;cl_kernel ks2=clCreateKernel(ps,"scat",&es);CHECK_CL(es,"scat");
        clSetKernelArg(ks2,0,sizeof(cl_mem),&head_q);clSetKernelArg(ks2,1,sizeof(cl_mem),&out);
        clSetKernelArg(ks2,2,sizeof(int),&seq);clSetKernelArg(ks2,3,sizeof(int),&E);clSetKernelArg(ks2,4,sizeof(int),&h);clSetKernelArg(ks2,5,sizeof(int),&Dv);
        {size_t g2[2]={align_up(seq,16),align_up(D,16)};size_t l2[2]={16,16};clEnqueueNDRangeKernel(queue,ks2,2,NULL,g2,l2,0,NULL,NULL);}
        clReleaseKernel(ks2);clReleaseProgram(ps);
    }
}

// ============================================================
// Pre-compute cross-attention K,V from encoder output for all heads
// encoder_out: [src_len, E]
// cache->cross_k/cross_v: [nhead * src_len * d_k] (flat per-head storage)
// ============================================================
static void precompute_cross_kv(LayerParams *L, cl_mem encoder_out, int src_len,
                                 CrossAttnWeights *cw, LayerCache *cache) {
    int E = D_MODEL, H = NHEAD, D = D_K;

    // Project K: [src_len, E] × W_k[E, E] → K_proj[src_len, E]
    cl_mem k_proj = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)src_len * E * sizeof(float), NULL, &(cl_int){0});
    cl_mem v_proj = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)src_len * E * sizeof(float), NULL, &(cl_int){0});
    linear(encoder_out, cw->w_k, cw->b_k, k_proj, src_len, E, E);
    linear(encoder_out, cw->w_v, cw->b_v, v_proj, src_len, E, E);

    // Extract per-head and store in cache with per-head offset
    int per_head_stride = src_len * D;  // each head gets src_len * D elements in cache
    for (int h = 0; h < H; h++) {
        const char *kext = "\n"
        "__kernel void ext_head_all(__global const float *proj,              \n"
        "    __global float *cache, const int seq, const int E,              \n"
        "    const int h_idx, const int D, const int h_off) {               \n"
        "    int s = get_global_id(0); int d = get_global_id(1);            \n"
        "    if (s >= seq || d >= D) return;                                 \n"
        "    cache[h_off + s*D+d] = proj[s*E + h_idx*D + d];               \n"
        "}\n";
        cl_program p = build_prog(kext, "");
        cl_int err; cl_kernel k = clCreateKernel(p, "ext_head_all", &err);
        CHECK_CL(err, "k");
        int h_off = h * per_head_stride;
        // K
        clSetKernelArg(k, 0, sizeof(cl_mem), &k_proj);
        clSetKernelArg(k, 1, sizeof(cl_mem), &cache->cross_k);
        clSetKernelArg(k, 2, sizeof(int), &src_len);
        clSetKernelArg(k, 3, sizeof(int), &E);
        clSetKernelArg(k, 4, sizeof(int), &h);
        clSetKernelArg(k, 5, sizeof(int), &D);
        clSetKernelArg(k, 6, sizeof(int), &h_off);
        size_t g[2] = {align_up(src_len, 16), align_up(D, 16)};
        size_t l[2] = {16, 16};
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g, l, 0, NULL, NULL);
        // V
        clSetKernelArg(k, 0, sizeof(cl_mem), &v_proj);
        clSetKernelArg(k, 1, sizeof(cl_mem), &cache->cross_v);
        size_t g2[2] = {align_up(src_len, 16), align_up(D, 16)};
        clEnqueueNDRangeKernel(queue, k, 2, NULL, g2, l, 0, NULL, NULL);
        clReleaseKernel(k); clReleaseProgram(p);
    }
    clReleaseMemObject(k_proj);
    clReleaseMemObject(v_proj);
}

// ============================================================
// Cross-attention for one new token
// x_norm: [1, E] (norm2 output)
// ============================================================
static void cross_attn_incremental(CrossAttnWeights *cw, cl_mem x_norm,
                                    cl_mem tmp_q, cl_mem tmp_out,
                                    cl_mem head_q, cl_mem head_k, cl_mem head_v,
                                    cl_mem scores, cl_mem probs,
                                    LayerCache *cache, int src_len) {
    int E = D_MODEL, H = NHEAD, D = D_K;

    // Project Q: [1, E] × W_q[E, E] → [1, E]
    linear(x_norm, cw->w_q, cw->b_q, tmp_q, 1, E, E);

    // Zero merged output
    const char *kzero = "\n"
    "__kernel void zero_buf(__global float *x, const int n) {\n"
    "    int i = get_global_id(0); if (i < n) x[i] = 0.0f;\n"
    "}\n";
    cl_program pz = build_prog(kzero, "");
    cl_int ez; cl_kernel kz = clCreateKernel(pz, "zero_buf", &ez);
    CHECK_CL(ez, "kz");
    int nelt = E;
    clSetKernelArg(kz, 0, sizeof(cl_mem), &tmp_out);
    clSetKernelArg(kz, 1, sizeof(int), &nelt);
    size_t gz = align_up(E, 256), lz = 256;
    clEnqueueNDRangeKernel(queue, kz, 1, NULL, &gz, &lz, 0, NULL, NULL);
    clReleaseKernel(kz); clReleaseProgram(pz);

    for (int h = 0; h < H; h++) {
        // Extract Q_h from Q projection
        extract_head_single(tmp_q, head_q, h, 0);

        // Cross-attention: Q_h against cross K/V with per-head offset
        {
            int head_off = h * src_len * D;
            float scale = 1.0f / sqrtf((float)D);
            const char *kqk = "\n"
            "__kernel void qk_inc2(__global const float *Q,                  \n"
            "    __global const float *K_cache, __global float *S,           \n"
            "    const int D, const int Klen, const float sc,                \n"
            "    const int h_off) {                                           \n"
            "    int j = get_global_id(0); if (j >= Klen) return;           \n"
            "    float sum = 0;                                              \n"
            "    for (int d = 0; d < D; d++) sum += Q[d] * K_cache[h_off + j*D+d];\n"
            "    S[j] = sum * sc;\n"
            "}\n";
            cl_program pq = build_prog(kqk, "");
            cl_int eq; cl_kernel kq = clCreateKernel(pq, "qk_inc2", &eq);
            CHECK_CL(eq, "kq");
            clSetKernelArg(kq, 0, sizeof(cl_mem), &head_q);
            clSetKernelArg(kq, 1, sizeof(cl_mem), &cache->cross_k);
            clSetKernelArg(kq, 2, sizeof(cl_mem), &scores);
            clSetKernelArg(kq, 3, sizeof(int), &D);
            clSetKernelArg(kq, 4, sizeof(int), &src_len);
            float sc = scale;
            clSetKernelArg(kq, 5, sizeof(float), &sc);
            clSetKernelArg(kq, 6, sizeof(int), &head_off);
            size_t gs = align_up(src_len, 256), ls = 256;
            clEnqueueNDRangeKernel(queue, kq, 1, NULL, &gs, &ls, 0, NULL, NULL);
            clReleaseKernel(kq); clReleaseProgram(pq);
        }

        softmax_fused(scores, probs, 1, src_len);

        {
            int head_off = h * src_len * D;
            const char *kpv = "\n"
            "__kernel void attn_v_inc2(__global const float *P,              \n"
            "    __global const float *V_cache, __global float *O,           \n"
            "    const int D, const int Klen, const int h_off) {              \n"
            "    int d = get_global_id(0); if (d >= D) return; float sum = 0;\n"
            "    for (int j = 0; j < Klen; j++) sum += P[j] * V_cache[h_off + j*D+d];\n"
            "    O[d] = sum;\n"
            "}\n";
            cl_program pv = build_prog(kpv, "");
            cl_int ev; cl_kernel kv = clCreateKernel(pv, "attn_v_inc2", &ev);
            CHECK_CL(ev, "kv");
            clSetKernelArg(kv, 0, sizeof(cl_mem), &probs);
            clSetKernelArg(kv, 1, sizeof(cl_mem), &cache->cross_v);
            clSetKernelArg(kv, 2, sizeof(cl_mem), &head_q);
            clSetKernelArg(kv, 3, sizeof(int), &D);
            clSetKernelArg(kv, 4, sizeof(int), &src_len);
            clSetKernelArg(kv, 5, sizeof(int), &head_off);
            size_t gv = align_up(D_K, 256), lv = 256;
            clEnqueueNDRangeKernel(queue, kv, 1, NULL, &gv, &lv, 0, NULL, NULL);
            clReleaseKernel(kv); clReleaseProgram(pv);
        }

        scatter_head_single(head_q, tmp_out, h);
    }
}

// ============================================================
// Main
// ============================================================
int main(int argc, char **argv) {
    int max_new_tokens = 32;
    if (argc > 1) max_new_tokens = atoi(argv[1]);

    printf("==== KV Cache start ====\n"); fflush(stdout);
    printf("  KV Cache Incremental Decoding: E12/D6, d=%d, h=%d\n", D_MODEL, NHEAD);
    printf("  Max new tokens: %d\n", max_new_tokens);
    printf("============================================================\n\n");
    fflush(stdout);

    printf("cl_init...\n"); fflush(stdout);
    cl_init();
    cl_uint cu; clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    printf("Device: %s | CUs: %u\n\n", dev_name, cu);
    fflush(stdout);

    // Load weights
    printf("Loading weights...\n"); fflush(stdout);
    weights_open("/data/local/tmp/learningCL/model.bin");

    cl_mem embed_weight = load_weight("src_embed.weight");
    cl_mem output_bias  = load_weight("output_bias");

    // Positional encoding
    float *pe_host = malloc(MAX_SEQ * D_MODEL * sizeof(float));
    for (int p = 0; p < MAX_SEQ; p++)
        for (int d = 0; d < D_MODEL; d++) {
            float rate = p / powf(10000.0f, (2.0f * (d/2)) / (float)D_MODEL);
            pe_host[p * D_MODEL + d] = (d % 2 == 0) ? sinf(rate) : cosf(rate);
        }
    cl_mem pe_table = clCreateBuffer(ctx, CL_MEM_READ_ONLY, MAX_SEQ * D_MODEL * sizeof(float), NULL, &(cl_int){0});
    clEnqueueWriteBuffer(queue, pe_table, CL_TRUE, 0, MAX_SEQ * D_MODEL * sizeof(float), pe_host, 0, NULL, NULL);
    free(pe_host);

    printf("Loading encoder layers...\n"); fflush(stdout);
    // Load encoder layers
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

    printf("Loading decoder layers...\n"); fflush(stdout);
    CrossAttnWeights cross_w[DEC_LAYERS];
    // Load decoder layers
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
        {
            char nw[256], nb[256];
            param_name(nw, "transformer.decoder", i, "multihead_attn.in_proj_weight");
            param_name(nb, "transformer.decoder", i, "multihead_attn.in_proj_bias");
            load_cross_weights(nw, nb, &cross_w[i]);
        }
        param_name(pn, "transformer.decoder", i, "multihead_attn.out_proj.weight");L->w_out_cross = load_weight(pn);
        param_name(pn, "transformer.decoder", i, "multihead_attn.out_proj.bias"); L->b_out_cross = load_weight(pn);
    }

    printf("Loading final norms...\n"); fflush(stdout);
    cl_mem final_ln_w = load_weight("transformer.encoder.norm.weight");
    cl_mem final_ln_b = load_weight("transformer.encoder.norm.bias");
    cl_mem dec_final_ln_w = load_weight("transformer.decoder.norm.weight");
    cl_mem dec_final_ln_b = load_weight("transformer.decoder.norm.bias");
    printf("Final norms loaded. Alloc scratch...\n"); fflush(stdout);

    // Input: read source tokens from file
    printf("  Reading source tokens...\n"); fflush(stdout);
    int src_len = 0;
    int *src_tokens = NULL;
    {
        FILE *fs = fopen("/data/local/tmp/learningCL/ref_src_ids.bin", "rb");
        printf("  fopen done. fs=%p\n", (void*)fs); fflush(stdout);
        if (fs) {
            fseek(fs, 0, SEEK_END); src_len = ftell(fs) / 4; fseek(fs, 0, SEEK_SET);
            src_tokens = malloc(src_len * sizeof(int));
            fread(src_tokens, 4, src_len, fs); fclose(fs);
            printf("Loaded %d source tokens from ref_src_ids.bin\n", src_len);
        } else {
            src_len = 16;
            src_tokens = malloc(src_len * sizeof(int));
            for (int i = 0; i < src_len; i++) src_tokens[i] = 1 + (rand() % 100);
            printf("Using %d random source tokens\n", src_len);
        }
    }

    // Scratch buffers for encoder (same as 16_assembly)
    int n_elt_src = src_len * D_MODEL;
    int head_sz_src = src_len * D_K;
    int scores_sz_src = src_len * src_len;
    cl_mem tmp_qkv  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)src_len * 3 * D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_attn = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt_src * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_ff   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, (size_t)src_len * D_FF * sizeof(float), NULL, &(cl_int){0});
    cl_mem tmp_norm = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt_src * sizeof(float), NULL, &(cl_int){0});
    cl_mem head_q  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_sz_src * sizeof(float), NULL, &(cl_int){0});
    cl_mem head_k  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_sz_src * sizeof(float), NULL, &(cl_int){0});
    cl_mem head_v  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, head_sz_src * sizeof(float), NULL, &(cl_int){0});
    cl_mem scores  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, scores_sz_src * sizeof(float), NULL, &(cl_int){0});
    cl_mem probs   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, scores_sz_src * sizeof(float), NULL, &(cl_int){0});
    cl_mem encoder_out = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n_elt_src * sizeof(float), NULL, &(cl_int){0});

    cl_mem d_src_tokens = clCreateBuffer(ctx, CL_MEM_READ_ONLY, src_len * sizeof(int), NULL, &(cl_int){0});
    clEnqueueWriteBuffer(queue, d_src_tokens, CL_TRUE, 0, src_len * sizeof(int), src_tokens, 0, NULL, NULL);

    // ── ENCODER ──────────────────────────────────────────────
    printf("=== Encoder (%d layers, src_len=%d) ===\n", ENC_LAYERS, src_len);
    float embed_scale = sqrtf((float)D_MODEL);
    embed(embed_weight, d_src_tokens, tmp_attn, src_len, embed_scale);
    add_pe(tmp_attn, pe_table, src_len);

    // Encoder layers (reuse the encoder_layer logic from 16_assembly — simplified inline here)
    for (int l = 0; l < ENC_LAYERS; l++) {
        LayerParams *L = &enc_layers[l];
        int E = D_MODEL;
        int n_elt = src_len * E;
        // Self-attn
        layernorm(tmp_attn, L->ln1_w, L->ln1_b, tmp_norm, src_len, E);
        linear(tmp_norm, L->w_qkv, L->b_qkv, tmp_qkv, src_len, E, 3*E);
        // Full MHA (use helper, avoids recompiling kernels per-layer)
        encoder_mha(tmp_qkv, tmp_norm, src_len, head_q, head_k, head_v, scores, probs);
        linear(tmp_norm, L->w_out, L->b_out, tmp_qkv, src_len, E, E);
        residual_add(tmp_attn, tmp_qkv, tmp_attn, n_elt);
        // FFN
        layernorm(tmp_attn, L->ln2_w, L->ln2_b, tmp_norm, src_len, E);
        linear(tmp_norm, L->w1, L->b1, tmp_ff, src_len, E, D_FF);
        gelu_act(tmp_ff, tmp_ff, src_len * D_FF);
        linear(tmp_ff, L->w2, L->b2, tmp_norm, src_len, D_FF, E);
        residual_add(tmp_attn, tmp_norm, tmp_attn, n_elt);
    }
    layernorm(tmp_attn, final_ln_w, final_ln_b, encoder_out, src_len, D_MODEL);
    printf("  Encoder done.\n");

    // ── INIT KV CACHES ───────────────────────────────────────
    int max_len = MAX_SEQ;
    LayerCache caches[DEC_LAYERS];
    size_t cache_kv_bytes = (size_t)NHEAD * max_len * D_K * sizeof(float);
    size_t cross_kv_bytes = (size_t)NHEAD * src_len * D_K * sizeof(float);
    for (int i = 0; i < DEC_LAYERS; i++) {
        caches[i].self_k = clCreateBuffer(ctx, CL_MEM_READ_WRITE, cache_kv_bytes, NULL, &(cl_int){0});
        caches[i].self_v = clCreateBuffer(ctx, CL_MEM_READ_WRITE, cache_kv_bytes, NULL, &(cl_int){0});
        caches[i].cross_k = clCreateBuffer(ctx, CL_MEM_READ_WRITE, cross_kv_bytes, NULL, &(cl_int){0});
        caches[i].cross_v = clCreateBuffer(ctx, CL_MEM_READ_WRITE, cross_kv_bytes, NULL, &(cl_int){0});
    }

    // Pre-compute cross-attention K,V for all decoder layers
    printf("Precomputing cross-attention K,V...\n");
    for (int i = 0; i < DEC_LAYERS; i++) {
        precompute_cross_kv(&dec_layers[i], encoder_out, src_len, &cross_w[i], &caches[i]);
    }
    printf("  Cross K,V ready.\n");

    // ── DECODE SCRATCH BUFFERS ───────────────────────────────
    cl_mem dec_x       = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_tmp_norm = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_tmp_qkv  = clCreateBuffer(ctx, CL_MEM_READ_WRITE, 3 * D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_tmp_attn = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_tmp_ff   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_FF * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_tmp_q    = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_MODEL * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_head_q   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_K * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_head_k   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_K * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_head_v   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, D_K * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_logits   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, VOCAB_SIZE * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_scores   = clCreateBuffer(ctx, CL_MEM_READ_WRITE, MAX_SEQ * sizeof(float), NULL, &(cl_int){0});
    cl_mem dec_probs    = clCreateBuffer(ctx, CL_MEM_READ_WRITE, MAX_SEQ * sizeof(float), NULL, &(cl_int){0});
    cl_mem d_one_tok    = clCreateBuffer(ctx, CL_MEM_READ_ONLY, sizeof(int), NULL, &(cl_int){0});

    // ── INCREMENTAL DECODE ──────────────────────────────────
    printf("\n=== Incremental Decode ===\n");
    int cur_tok = BOS_ID;
    int generated[256] = {0};
    int gen_count = 0;

    for (int step = 0; step < max_new_tokens; step++) {
        // Embed current token with position = step
        clEnqueueWriteBuffer(queue, d_one_tok, CL_TRUE, 0, sizeof(int), &cur_tok, 0, NULL, NULL);
        embed(embed_weight, d_one_tok, dec_x, 1, embed_scale);

        // Add positional encoding for position `step`
        {
            const char *kpe1 = "\n"
            "__kernel void add_pe1(__global float *x, __global const float *pe,\n"
            "    const int d_model, const int pos) {\n"
            "    int d = get_global_id(0); if (d >= d_model) return;\n"
            "    x[d] += pe[pos*d_model + d];\n"
            "}\n";
            cl_program pp = build_prog(kpe1, "");
            cl_int ep; cl_kernel kp = clCreateKernel(pp, "add_pe1", &ep); CHECK_CL(ep, "kp");
            clSetKernelArg(kp, 0, sizeof(cl_mem), &dec_x);
            clSetKernelArg(kp, 1, sizeof(cl_mem), &pe_table);
            int d = D_MODEL;
            clSetKernelArg(kp, 2, sizeof(int), &d);
            clSetKernelArg(kp, 3, sizeof(int), &step);
            size_t gpe = align_up(D_MODEL, 256), lpe = 256;
            clEnqueueNDRangeKernel(queue, kp, 1, NULL, &gpe, &lpe, 0, NULL, NULL);
            clReleaseKernel(kp); clReleaseProgram(pp);
        }

        // Run decoder layers
        for (int l = 0; l < DEC_LAYERS; l++) {
            LayerParams *L = &dec_layers[l];
            LayerCache *cache = &caches[l];
            int E = D_MODEL;

            // Self-attention
            layernorm(dec_x, L->ln1_w, L->ln1_b, dec_tmp_norm, 1, E);
            self_attn_incremental(L, dec_tmp_norm, dec_tmp_qkv, dec_tmp_attn,
                                   dec_head_q, dec_head_k, dec_head_v,
                                   dec_scores, dec_probs, cache, step);
            // out_proj
            linear(dec_tmp_attn, L->w_out, L->b_out, dec_tmp_q, 1, E, E);
            residual_add(dec_x, dec_tmp_q, dec_x, E);

            // Cross-attention
            layernorm(dec_x, L->ln2_w, L->ln2_b, dec_tmp_norm, 1, E);
            cross_attn_incremental(&cross_w[l], dec_tmp_norm,
                                    dec_tmp_q, dec_tmp_attn,
                                    dec_head_q, dec_head_k, dec_head_v,
                                    dec_scores, dec_probs, cache, src_len);
            linear(dec_tmp_attn, L->w_out_cross, L->b_out_cross, dec_tmp_q, 1, E, E);
            residual_add(dec_x, dec_tmp_q, dec_x, E);

            // FFN
            layernorm(dec_x, L->ln3_w, L->ln3_b, dec_tmp_norm, 1, E);
            linear(dec_tmp_norm, L->w1, L->b1, dec_tmp_ff, 1, E, D_FF);
            gelu_act(dec_tmp_ff, dec_tmp_ff, D_FF);
            linear(dec_tmp_ff, L->w2, L->b2, dec_tmp_norm, 1, D_FF, E);
            residual_add(dec_x, dec_tmp_norm, dec_x, E);
        }

        // Final norm + output projection
        layernorm(dec_x, dec_final_ln_w, dec_final_ln_b, dec_tmp_norm, 1, D_MODEL);
        linear(dec_tmp_norm, embed_weight, output_bias, dec_logits, 1, D_MODEL, VOCAB_SIZE);

        // Read logits, pick next token (greedy)
        {
            float *h_logits = malloc(VOCAB_SIZE * sizeof(float));
            clEnqueueReadBuffer(queue, dec_logits, CL_TRUE, 0, VOCAB_SIZE * sizeof(float), h_logits, 0, NULL, NULL);
            int next = 0; float best = -1e9f;
            for (int v = 0; v < VOCAB_SIZE; v++) {
                if (h_logits[v] > best && v != PAD_IDX) { best = h_logits[v]; next = v; }
            }
            free(h_logits);
            generated[gen_count++] = cur_tok;
            if (step == 0) printf("  Step %d: tok=%d → next=%d (logit=%.1f)\n", step, cur_tok, next, best);
            cur_tok = next;
            if (cur_tok == EOS_ID) {
                generated[gen_count++] = EOS_ID;
                printf("  EOS at step %d\n", step + 1);
                break;
            }
        }
    }

    printf("\nGenerated tokens (%d): [", gen_count);
    for (int i = 0; i < gen_count && i < 30; i++) printf("%d,", generated[i]);
    printf("]\n");

    // ── Performance Summary ──────────────────────────────────
    printf("\n=== Performance Summary ===\n");
    printf("  Encoder: %d layers, src_len=%d\n", ENC_LAYERS, src_len);
    printf("  Decoder: %d layers, KV cached incremental\n", DEC_LAYERS);
    printf("  Generated: %d tokens\n", gen_count);

    printf("\n--- JSON ---\n");
    printf("{\"benchmark\":\"kv_cache\",\"src_len\":%d,\"gen_tokens\":%d}\n", src_len, gen_count);

    // Cleanup
    clReleaseMemObject(embed_weight); clReleaseMemObject(output_bias);
    clReleaseMemObject(pe_table); clReleaseMemObject(final_ln_w); clReleaseMemObject(final_ln_b);
    clReleaseMemObject(dec_final_ln_w); clReleaseMemObject(dec_final_ln_b);
    clReleaseMemObject(tmp_qkv); clReleaseMemObject(tmp_attn); clReleaseMemObject(tmp_ff);
    clReleaseMemObject(tmp_norm); clReleaseMemObject(head_q); clReleaseMemObject(head_k);
    clReleaseMemObject(head_v); clReleaseMemObject(scores); clReleaseMemObject(probs);
    clReleaseMemObject(encoder_out); clReleaseMemObject(d_src_tokens);
    clReleaseMemObject(dec_x); clReleaseMemObject(dec_tmp_norm); clReleaseMemObject(dec_tmp_qkv);
    clReleaseMemObject(dec_tmp_attn); clReleaseMemObject(dec_tmp_ff); clReleaseMemObject(dec_tmp_q);
    clReleaseMemObject(dec_head_q); clReleaseMemObject(dec_head_k); clReleaseMemObject(dec_head_v);
    clReleaseMemObject(dec_logits); clReleaseMemObject(dec_scores); clReleaseMemObject(dec_probs);
    clReleaseMemObject(d_one_tok);
    for (int i = 0; i < DEC_LAYERS; i++) {
        clReleaseMemObject(caches[i].self_k); clReleaseMemObject(caches[i].self_v);
        clReleaseMemObject(caches[i].cross_k); clReleaseMemObject(caches[i].cross_v);
        clReleaseMemObject(cross_w[i].w_q); clReleaseMemObject(cross_w[i].w_k);
        clReleaseMemObject(cross_w[i].w_v); clReleaseMemObject(cross_w[i].b_q);
        clReleaseMemObject(cross_w[i].b_k); clReleaseMemObject(cross_w[i].b_v);
    }
    free(src_tokens);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
    printf("\nDone.\n");
    return 0;
}
