#!/usr/bin/env python3
"""
Export PyTorch checkpoint weights to flat binary files for OpenCL inference.

Usage:
  python3 scripts/export_weights.py [checkpoint.pt] [--out_dir weights/]

This exports EVERY parameter as a .bin file, with a weights.map index.
Linear weight matrices are TRANSPOSED from PyTorch's (out,in) to our (in,out).
"""
import torch
import sys
import os
import struct
from pathlib import Path

CHECKPOINT = sys.argv[1] if len(sys.argv) > 1 else \
    "runs/baseline_e12d6/checkpoints/step_685000.pt"
OUT_DIR = sys.argv[3] if len(sys.argv) > 3 else \
    (sys.argv[2] if len(sys.argv) > 2 else "weights")

OUT_DIR = Path(OUT_DIR)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Locate checkpoint
if not os.path.exists(CHECKPOINT):
    # Try relative to cn-en project
    alt = Path("/Users/wangjiandong/code/model/cn-en/CN-EN/cn-en") / CHECKPOINT
    if alt.exists():
        CHECKPOINT = str(alt)

print(f"Loading: {CHECKPOINT}")
ckpt = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
model = ckpt['model']  # state_dict of parameter_name -> tensor
step = ckpt.get('step', 'unknown')
print(f"Step: {step}")
print(f"Output dir: {OUT_DIR}")

# Parameter names that need TRANSPOSE for our GEMM:
# PyTorch Linear.weight is (out_features, in_features)
# Our GEMM needs B[in_features, out_features]
# So we transpose: our_weight = pytorch_weight.T
TRANSPOSE_PATTERNS = [
    '.weight',           # all Linear weights, embedding weight
]

def needs_transpose(name):
    """Check if this parameter is a Linear/Embedding weight that needs transpose."""
    if not (name.endswith('.weight') or name.endswith('_weight')):
        return False
    # Exclude LayerNorm weights (they are 1D)
    if 'norm' in name:
        return False
    return True

def get_short_name(name):
    """Convert PyTorch param name to our short file name."""
    # transformer.encoder.layers.0.self_attn.in_proj_weight -> enc0_self_attn.in_proj_weight
    name = name.replace('transformer.encoder.layers.', 'enc')
    name = name.replace('transformer.decoder.layers.', 'dec')
    name = name.replace('transformer.encoder.norm', 'enc_final_norm')
    name = name.replace('transformer.decoder.norm', 'dec_final_norm')
    name = name.replace('src_embed.', 'src_embed_')
    name = name.replace('tgt_embed.', 'tgt_embed_')
    return name

# Export each parameter
manifest = []
total_bytes = 0

for name, tensor in sorted(model.items()):
    if not isinstance(tensor, torch.Tensor):
        continue

    short_name = get_short_name(name)
    filename = short_name.replace('.', '_') + '.bin'

    # Convert to float32 numpy
    arr = tensor.detach().cpu().to(torch.float32).numpy()

    # Transpose if needed
    if needs_transpose(name) and arr.ndim == 2:
        arr = arr.T.copy()  # (out,in) -> (in,out)

    # Write raw binary
    filepath = OUT_DIR / filename
    arr.tofile(filepath)
    file_size = os.path.getsize(filepath)
    total_bytes += file_size

    manifest.append({
        'name': name,
        'short': short_name,
        'file': filename,
        'shape_pytorch': list(tensor.shape),
        'shape_exported': list(arr.shape),
        'transposed': needs_transpose(name) and tensor.ndim == 2,
        'dtype': str(arr.dtype),
        'size': file_size,
        'elements': arr.size,
    })

    if len(manifest) <= 3 or len(manifest) % 20 == 0:
        print(f"  {short_name:50s} {list(arr.shape)}  {'T' if manifest[-1]['transposed'] else ' '}  {file_size/1024:.0f} KB")

# Write manifest
with open(OUT_DIR / 'weights.map', 'w') as f:
    f.write(f"# Checkpoint: {CHECKPOINT}\n")
    f.write(f"# Step: {step}\n")
    f.write(f"# Total files: {len(manifest)}\n")
    f.write(f"# Total size: {total_bytes:,} bytes ({total_bytes/1024/1024:.1f} MB)\n")
    f.write(f"# Format: name | file | shape[] | elements | transposed\n")
    f.write(f"#\n")
    for m in manifest:
        shape_str = '[' + ','.join(str(d) for d in m['shape_exported']) + ']'
        f.write(f"{m['name']} | {m['file']} | {shape_str} | {m['elements']} | {1 if m['transposed'] else 0}\n")

print(f"\nExported {len(manifest)} parameters, {total_bytes/1024/1024:.1f} MB")
print(f"Manifest: {OUT_DIR / 'weights.map'}")

# Also generate a smaller C header with the weight map (for embedding)
with open(OUT_DIR / 'weights_index.h', 'w') as f:
    f.write("// Auto-generated weight index for Transformer model\n")
    f.write(f"// Step: {step}, {total_bytes/1024/1024:.1f} MB\n\n")
    for m in manifest:
        if 'embed' in m['name'] or 'output_bias' in m['name']:
            shape = ','.join(str(d) for d in m['shape_exported'])
            f.write(f"// {m['name']}: {shape} ({m['size']} bytes)\n")
    f.write(f"\n#define MODEL_WEIGHT_DIR \"{OUT_DIR}\"\n")
    f.write(f"#define MODEL_NUM_FILES {len(manifest)}\n")
