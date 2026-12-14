#!/usr/bin/env python3
"""Golden fixtures for vision.PaddleOCRProjector.

Runs the PaddleOCR-VL vision tower and projector from transformers' native
implementation (no remote code). Position-table interpolation is patched back to
the original PaddlePaddle code: bilinear, align_corners=False, no antialiasing.
transformers 5.x samples the table with linspace (align_corners=True), and
llama.cpp adds antialiasing. Both differ from the original whenever the patch
grid is not 27x27.

Writes, under vision/testdata/:
  paddleocr_tiny.gguf         a random-weight mmproj GGUF with the real layout
  paddleocr_tiny_ref.npz      its float64 projections for three test images
  paddleocr_sizes.json        smart_resize targets for a sweep of image sizes
and, when the real mmproj GGUF path is given:
  paddleocr_vision_real.npz   float32 projections of a rendered text image

Usage:
  PYTHONPATH=<deps> python scripts/golden_paddleocr_vision.py [PaddleOCR-VL-1.5-mmproj.gguf]
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType
from transformers.models.paddleocr_vl import modeling_paddleocr_vl as M
from transformers.models.paddleocr_vl.configuration_paddleocr_vl import (
    PaddleOCRVisionConfig,
    PaddleOCRVLConfig,
)

OUT = os.path.join(os.path.dirname(__file__), "..", "vision", "testdata")
PATCH = 14


def original_embeddings_forward(self, pixel_values, grid_thw=None, **kwargs):
    """PaddleOCR-VL's own SiglipVisionEmbeddings for one image."""
    _, n, c, p, _ = pixel_values.shape
    x = pixel_values.reshape(n, c, p, p).to(self.patch_embedding.weight.dtype)
    emb = self.patch_embedding(x).flatten(1)
    (_, h, w), = grid_thw.tolist()
    side = int(self.position_embedding.weight.shape[0] ** 0.5)
    table = self.position_embedding.weight.reshape(1, side, side, -1).permute(0, 3, 1, 2)
    pos = F.interpolate(table, size=(h, w), mode="bilinear", align_corners=False)
    return emb + pos.permute(0, 2, 3, 1).reshape(h * w, -1)


M.PaddleOCRVisionEmbeddings.forward = original_embeddings_forward


def smart_resize(height, width, factor=28, min_pixels=112896, max_pixels=1003520):
    """The original image processor's sizing rule, verbatim."""
    if height < factor:
        width = round((width * factor) / height)
        height = factor
    if width < factor:
        height = round((height * factor) / width)
        width = factor
    if max(height, width) / min(height, width) > 200:
        raise ValueError("aspect ratio")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = math.floor(height / beta / factor) * factor
        w_bar = math.floor(width / beta / factor) * factor
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def build(width, heads, layers, hidden, side, text_width, dtype):
    vcfg = PaddleOCRVisionConfig(hidden_size=width, intermediate_size=hidden, num_hidden_layers=layers,
                                 num_attention_heads=heads, patch_size=PATCH, image_size=side * PATCH,
                                 layer_norm_eps=1e-6, hidden_act="gelu_pytorch_tanh", spatial_merge_size=2)
    cfg = PaddleOCRVLConfig(vision_config=vcfg.to_dict(), text_config={"hidden_size": text_width})
    vision = M.PaddleOCRVisionModel(vcfg).to(dtype).eval()
    projector = M.PaddleOCRProjector(cfg).to(dtype).eval()
    return vision, projector


def gguf_names(layers):
    """GGUF tensor name -> transformers parameter, for the vision model and projector."""
    names = {
        "v.patch_embd.weight": "v:vision_model.embeddings.patch_embedding.weight",
        "v.patch_embd.bias": "v:vision_model.embeddings.patch_embedding.bias",
        "v.position_embd.weight": "v:vision_model.embeddings.position_embedding.weight",
        "v.post_ln.weight": "v:vision_model.post_layernorm.weight",
        "v.post_ln.bias": "v:vision_model.post_layernorm.bias",
        "mm.input_norm.weight": "p:pre_norm.weight",
        "mm.input_norm.bias": "p:pre_norm.bias",
        "mm.1.weight": "p:linear_1.weight",
        "mm.1.bias": "p:linear_1.bias",
        "mm.2.weight": "p:linear_2.weight",
        "mm.2.bias": "p:linear_2.bias",
    }
    parts = {"ln1": "layer_norm1", "ln2": "layer_norm2", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
             "attn_v": "self_attn.v_proj", "attn_out": "self_attn.out_proj", "ffn_up": "mlp.fc1", "ffn_down": "mlp.fc2"}
    for i in range(layers):
        for g, h in parts.items():
            for kind in ("weight", "bias"):
                names[f"v.blk.{i}.{g}.{kind}"] = f"v:vision_model.encoder.layers.{i}.{h}.{kind}"
    return names


def module_param(vision, projector, ref):
    owner, name = ref.split(":", 1)
    return dict((vision if owner == "v" else projector).named_parameters())[name]


def project(vision, projector, rgb):
    """rgb: uint8 [H, W, 3] with sides divisible by 28."""
    h, w = rgb.shape[0] // PATCH, rgb.shape[1] // PATCH
    dtype = next(vision.parameters()).dtype
    x = torch.tensor(rgb, dtype=torch.float64).permute(2, 0, 1) / 255.0
    x = ((x - 0.5) / 0.5).to(dtype)
    patches = x.reshape(3, h, PATCH, w, PATCH).permute(1, 3, 0, 2, 4).reshape(1, h * w, 3, PATCH, PATCH)
    grid = torch.tensor([[1, h, w]])
    with torch.no_grad():
        feats = vision(pixel_values=patches, grid_thw=grid).last_hidden_state.reshape(h * w, -1)
        return projector(feats, grid).numpy()


def pattern(height, width, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:height, 0:width]
    base = np.stack([(xx * 7 + yy * 3) % 256, (xx * 2 + yy * 11) % 256, (xx * yy) % 256], axis=-1)
    return ((base + rng.integers(0, 40, base.shape)) % 256).astype(np.uint8)


def tiny():
    torch.manual_seed(1968)
    width, heads, layers, hidden, side, text_width = 32, 2, 2, 40, 5, 24
    vision, projector = build(width, heads, layers, hidden, side, text_width, torch.float64)
    names = gguf_names(layers)
    with torch.no_grad():
        for g, ref in names.items():
            p = module_param(vision, projector, ref)
            scale = 1.0 if g.endswith("ln1.weight") or g.endswith("ln2.weight") or "norm.weight" in g or "post_ln.weight" in g else 0.2
            values = torch.randn(p.shape, dtype=torch.float64) * scale
            if scale == 1.0:
                values = 1 + 0.1 * values
            p.copy_(values.to(torch.float32).to(torch.float64))  # f32-exact, as stored in the GGUF
    w = GGUFWriter(os.path.join(OUT, "paddleocr_tiny.gguf"), "clip")
    w.add_bool("clip.has_vision_encoder", True)
    w.add_string("clip.projector_type", "paddleocr")
    w.add_uint32("clip.vision.projection_dim", text_width)
    w.add_uint32("clip.vision.image_size", 1001)
    w.add_uint32("clip.vision.patch_size", PATCH)
    w.add_uint32("clip.vision.embedding_length", width)
    w.add_uint32("clip.vision.feed_forward_length", hidden)
    w.add_uint32("clip.vision.block_count", layers)
    w.add_uint32("clip.vision.attention.head_count", heads)
    w.add_float32("clip.vision.attention.layer_norm_epsilon", 1e-6)
    w.add_array("clip.vision.image_mean", [0.5, 0.5, 0.5])
    w.add_array("clip.vision.image_std", [0.5, 0.5, 0.5])
    w.add_uint32("clip.vision.image_min_pixels", 28 * 28)
    w.add_uint32("clip.vision.image_max_pixels", 28 * 28 * 64)
    w.add_bool("clip.use_gelu", True)
    for g, ref in names.items():
        w.add_tensor(g, module_param(vision, projector, ref).detach().to(torch.float32).numpy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    refs = {}
    for name, (height, width_px, seed) in {"a": (28, 84, 1), "b": (112, 56, 2), "c": (56, 196, 3)}.items():
        rgb = pattern(height, width_px, seed)
        refs[name + "_rgb"] = rgb.astype(np.float32)  # GoAI's npz reader takes floats only
        refs[name + "_out"] = project(vision, projector, rgb)
    np.savez_compressed(os.path.join(OUT, "paddleocr_tiny_ref.npz"), **refs)


def sizes():
    cases = []
    for h in (1, 5, 20, 27, 28, 29, 41, 42, 43, 70, 100, 335, 336, 337, 500, 1000, 1001, 2000, 4000):
        for w in (3, 28, 55, 56, 57, 300, 336, 999, 1000, 3000, 5000):
            try:
                rh, rw = smart_resize(h, w)
            except ValueError:
                rh, rw = 0, 0
            cases.append([w, h, rw, rh])
    with open(os.path.join(OUT, "paddleocr_sizes.json"), "w") as f:
        json.dump({"min_pixels": 112896, "max_pixels": 1003520, "factor": 28,
                   "cases_width_height_to_width_height": cases}, f)


def real(path):
    from PIL import Image, ImageDraw

    reader = GGUFReader(path)
    meta = {f.name: f for f in reader.fields.values()}
    layers = int(meta["clip.vision.block_count"].parts[-1][0])
    vision, projector = build(1152, 16, layers, 4304, 27, 1024, torch.float32)
    names = gguf_names(layers)
    seen = set()
    with torch.no_grad():
        for t in reader.tensors:
            if t.name not in names:
                continue
            data = np.array(t.data)
            if t.tensor_type == GGMLQuantizationType.BF16:
                data = (np.frombuffer(data.tobytes(), dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
            p = module_param(vision, projector, names[t.name])
            p.copy_(torch.tensor(data.astype(np.float32)).reshape(p.shape))
            seen.add(t.name)
    missing = set(names) - seen
    assert not missing, missing
    img = Image.new("RGB", (392, 56), "white")
    draw = ImageDraw.Draw(img)
    draw.text((6, 8), "PaddleOCR-VL 1.5", fill="black", font_size=30)
    rgb = np.asarray(img, dtype=np.uint8)
    np.savez_compressed(os.path.join(OUT, "paddleocr_vision_real.npz"), rgb=rgb.astype(np.float32), out=project(vision, projector, rgb).astype(np.float32))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tiny()
    sizes()
    if len(sys.argv) > 1:
        real(sys.argv[1])
