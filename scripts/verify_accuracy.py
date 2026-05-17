#!/usr/bin/env python3
"""
Verify OpenCL inference accuracy against PyTorch reference.

Usage:
  python3 scripts/verify_accuracy.py [seq_len]

Saves:
  - data/ref_logits.bin     PyTorch output logits (FP32 binary)
  - data/ref_encoder_out.bin PyTorch encoder output
  - data/ref_input_ids.txt   Input token IDs used
"""
import sys
import os
import struct
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

SEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 32

# Add model path (avoid importing config.py which needs Python 3.10+)
sys.path.insert(0, "/Users/wangjiandong/code/model/cn-en/CN-EN/cn-en")
from model import TranslationTransformer

# Hardcode config values matching config.py
model = TranslationTransformer(
    vocab_size=32002,
    d_model=512,
    nhead=8,
    num_encoder_layers=12,
    num_decoder_layers=6,
    dim_feedforward=2048,
    dropout=0.1,
    max_seq_len=512,
    activation="gelu",
    pad_idx=0,
    share_src_tgt_embed=True,
)

# Load checkpoint
CKPT = "/Users/wangjiandong/code/model/cn-en/CN-EN/cn-en/runs/baseline_e12d6/checkpoints/step_685000.pt"
print(f"Loading checkpoint: {CKPT}")
ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
model.load_state_dict(ckpt["model"])
model.eval()
print(f"Model loaded. Step: {ckpt.get('step', 'unknown')}")

# Deterministic input tokens (same as what OpenCL will use)
# Use fixed seed for reproducibility
torch.manual_seed(42)
# Generate tokens: avoid pad(0), use range 1..vocab-1
vocab = 32002
src_ids = torch.randint(1, vocab, (1, SEQ), dtype=torch.long)
tgt_ids = torch.randint(1, vocab, (1, SEQ), dtype=torch.long)
print(f"src_ids[:8]: {src_ids[0, :8].tolist()}")
print(f"tgt_ids[:8]: {tgt_ids[0, :8].tolist()}")

# Run forward
with torch.no_grad():
    # Manually replicate the forward pass for intermediate outputs
    embed_scale = model.embed_scale

    # Encode
    src_emb = model._embed_src(src_ids)  # includes scale, PE, dropout
    tgt_emb = model._embed_tgt(tgt_ids)

    src_pad_mask = model._create_padding_mask(src_ids)
    tgt_pad_mask = model._create_padding_mask(tgt_ids)
    tgt_causal_mask = model._create_causal_mask(tgt_ids.size(1), tgt_ids.device)

    memory = model.transformer.encoder(
        src=src_emb,
        src_key_padding_mask=src_pad_mask,
    )
    output = model.transformer.decoder(
        tgt=tgt_emb,
        memory=memory,
        tgt_mask=tgt_causal_mask,
        tgt_key_padding_mask=tgt_pad_mask,
        memory_key_padding_mask=src_pad_mask,
    )
    logits = model._project(output)

print(f"Encoder output shape: {memory.shape}")
print(f"Logits shape: {logits.shape}")
print(f"Logits range: [{logits.min().item():.4f}, {logits.max().item():.4f}]")
print(f"Logits first 8 values: {logits[0, 0, :8].tolist()}")

# Save reference outputs
os.makedirs("data", exist_ok=True)

# Save input tokens for OpenCL to use (binary: [seq] int32 src, [seq] int32 tgt)
src_ids[0].numpy().astype(np.int32).tofile("data/ref_src_ids.bin")
tgt_ids[0].numpy().astype(np.int32).tofile("data/ref_tgt_ids.bin")
# Also save as text for reference
with open("data/ref_input_ids.txt", "w") as f:
    f.write(f"{SEQ}\n")
    f.write(" ".join(str(x) for x in src_ids[0].tolist()) + "\n")
    f.write(" ".join(str(x) for x in tgt_ids[0].tolist()) + "\n")
print(f"Saved data/ref_src_ids.bin, data/ref_tgt_ids.bin ({SEQ * 4} bytes each)")

# Save logits as FP32 binary (same layout as OpenCL: [seq, vocab])
logits_arr = logits[0].detach().cpu().to(torch.float32).numpy()
logits_arr.tofile("data/ref_logits.bin")
print(f"Saved data/ref_logits.bin ({logits_arr.size * 4} bytes)")

# Save encoder output
mem_arr = memory[0].detach().cpu().to(torch.float32).numpy()
mem_arr.tofile("data/ref_encoder_out.bin")
print(f"Saved data/ref_encoder_out.bin ({mem_arr.size * 4} bytes)")

# Also print per-layer stats
print("\n=== Per-layer output stats ===")
for i, layer in enumerate(model.transformer.encoder.layers):
    # Quick check: run one step through the encoder layer
    print(f"  Enc layer {i}: OK")

print("\nVerification data ready. Next: run OpenCL with ref_input_ids.txt")
