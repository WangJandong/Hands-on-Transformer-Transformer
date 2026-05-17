#!/usr/bin/env python3
"""Debug: save intermediate outputs from PyTorch for comparison."""
import sys, os
import numpy as np
import torch
import torch.nn.functional as F

SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 32
sys.path.insert(0, "/Users/wangjiandong/code/model/cn-en/CN-EN/cn-en")
from model import TranslationTransformer

model = TranslationTransformer(
    vocab_size=32002, d_model=512, nhead=8,
    num_encoder_layers=12, num_decoder_layers=6,
    dim_feedforward=2048, dropout=0.1,
    max_seq_len=512, activation="gelu",
    pad_idx=0, share_src_tgt_embed=True,
)

CKPT = "/Users/wangjiandong/code/model/cn-en/CN-EN/cn-en/runs/baseline_e12d6/checkpoints/step_685000.pt"
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()

# Load same input tokens
os.makedirs("data", exist_ok=True)
src_ids_np = np.fromfile("data/ref_src_ids.bin", dtype=np.int32).copy()
tgt_ids_np = np.fromfile("data/ref_tgt_ids.bin", dtype=np.int32).copy()
src_ids = torch.from_numpy(src_ids_np).unsqueeze(0).long()
tgt_ids = torch.from_numpy(tgt_ids_np).unsqueeze(0).long()

with torch.no_grad():
    embed_scale = model.embed_scale
    E = model.d_model

    # Step 1: Embedding + PE
    src_emb = model._embed_src(src_ids)
    print("=== Step 1: src_embed + scale + PE ===")
    arr = src_emb[0].numpy().astype(np.float32)
    arr.tofile("data/debug_01_embed.bin")
    print(f"Shape: {arr.shape}, range: [{arr.min():.4f}, {arr.max():.4f}]")
    print(f"First 4: {arr[0,:4]}")

    # Step 2: encoder layer 0, norm1
    enc0 = model.transformer.encoder.layers[0]
    x = src_emb
    x_norm1 = enc0.norm1(x)
    arr = x_norm1[0].numpy().astype(np.float32)
    arr.tofile("data/debug_02_enc0_norm1.bin")
    print(f"\n=== Step 2: enc0 norm1 === Shape: {arr.shape}, range: [{arr.min():.4f}, {arr.max():.4f}], first 4: {arr[0,:4]}")

    # Step 3: QKV projection
    qkv = F.linear(x_norm1, enc0.self_attn.in_proj_weight, enc0.self_attn.in_proj_bias)
    arr = qkv[0].numpy().astype(np.float32)
    arr.tofile("data/debug_03_enc0_qkv.bin")
    print(f"\n=== Step 3: enc0 QKV === Shape: {arr.shape}, range: [{arr.min():.4f}, {arr.max():.4f}], first 4: {arr[0,:4]}")

    # Step 4: QKV split into heads
    H, D = 8, 64
    q, k, v = qkv.chunk(3, dim=-1)
    q_h = q.view(1, SEQ, H, D).transpose(1, 2)
    k_h = k.view(1, SEQ, H, D).transpose(1, 2)
    v_h = v.view(1, SEQ, H, D).transpose(1, 2)
    arr_q = q_h[0, 0].numpy().astype(np.float32)  # head 0
    arr_q.tofile("data/debug_04_enc0_q_head0.bin")
    print(f"\n=== Step 4: enc0 Q head0 === Shape: {arr_q.shape}, first 4: {arr_q[0,:4]}")

    # Step 5: Q×K^T / sqrt(D)
    scale = 1.0 / np.sqrt(D)
    scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * scale
    arr = scores[0, 0].numpy().astype(np.float32)
    arr.tofile("data/debug_05_enc0_scores_h0.bin")
    print(f"\n=== Step 5: enc0 scores head0 === Shape: {arr.shape}, first row[:4]: {arr[0,:4]}")

    # Step 6: softmax
    probs = F.softmax(scores, dim=-1)
    arr = probs[0, 0].numpy().astype(np.float32)
    arr.tofile("data/debug_06_enc0_probs_h0.bin")
    print(f"\n=== Step 6: enc0 softmax head0 === first row[:4]: {arr[0,:4]}, row sum: {arr[0].sum():.4f}")

    # Step 7: ×V
    attn_h = torch.matmul(probs, v_h)
    arr = attn_h[0, 0].numpy().astype(np.float32)
    arr.tofile("data/debug_07_enc0_attn_h0.bin")
    print(f"\n=== Step 7: enc0 attention head0 === Shape: {arr.shape}, first 4: {arr[0,:4]}")

    # Step 8: merge heads
    attn_merged = attn_h.transpose(1, 2).contiguous().view(1, SEQ, H * D)
    arr = attn_merged[0].numpy().astype(np.float32)
    arr.tofile("data/debug_08_enc0_attn_merged.bin")
    print(f"\n=== Step 8: enc0 attention merged === Shape: {arr.shape}, first 4: {arr[0,:4]}")

    # Step 9: out_proj
    attn_out = enc0.self_attn.out_proj(attn_merged)
    arr = attn_out[0].numpy().astype(np.float32)
    arr.tofile("data/debug_09_enc0_attn_out.bin")
    print(f"\n=== Step 9: enc0 attn out_proj === Shape: {arr.shape}, first 4: {arr[0,:4]}")

    # Step 10: residual (dropout disabled in eval)
    x = x + attn_out
    arr = x[0].numpy().astype(np.float32)
    arr.tofile("data/debug_10_enc0_res1.bin")
    print(f"\n=== Step 10: enc0 after self-attn === first 4: {arr[0,:4]}")

    # Step 11: FFN norm
    x_norm2 = enc0.norm2(x)
    arr = x_norm2[0].numpy().astype(np.float32)
    arr.tofile("data/debug_11_enc0_norm2.bin")
    print(f"\n=== Step 11: enc0 norm2 === first 4: {arr[0,:4]}")

    # Step 12: FFN linear1 + GELU
    ffn_h = enc0.activation(enc0.linear1(x_norm2))
    arr = ffn_h[0].numpy().astype(np.float32)
    arr.tofile("data/debug_12_enc0_ffn1.bin")
    print(f"\n=== Step 12: enc0 FFN1+GELU === Shape: {arr.shape}, first 4: {arr[0,:4]}")

    # Step 13: FFN linear2
    ffn_out = enc0.linear2(ffn_h)
    arr = ffn_out[0].numpy().astype(np.float32)
    arr.tofile("data/debug_13_enc0_ffn2.bin")
    print(f"\n=== Step 13: enc0 FFN2 === first 4: {arr[0,:4]}")

    # Step 14: end of layer 0
    x = x + ffn_out
    arr = x[0].numpy().astype(np.float32)
    arr.tofile("data/debug_14_enc0_final.bin")
    print(f"\n=== Step 14: enc0 final output === first 4: {arr[0,:4]}")

    # Final encoder
    memory = model.transformer.encoder(src=src_emb, src_key_padding_mask=src_ids == 0)
    arr = memory[0].numpy().astype(np.float32)
    arr.tofile("data/debug_15_encoder_final.bin")
    print(f"\n=== Final encoder output === first 4: {arr[0,:4]}")

print("\nAll debug data saved to data/debug_*.bin")
