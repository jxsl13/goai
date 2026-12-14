#!/usr/bin/env python3
"""Golden fixture for gpu.GeneratePaddleOCRImage.

Runs PaddleOCR-VL-1.5 end to end in float64 with the native Transformers
implementation: vision tower and projector (original position-table
interpolation, see golden_paddleocr_vision.py), then the text decoder with
multimodal rotary positions from PaddleOCRVLModel.get_rope_index. Decoder
weights come from the GGUF, so the reference sees the same BF16 values as GoAI.

Renders nlp/gpu/testdata/paddleocr_line.png at 756x168 pixels, a multiple of
28 inside the pixel limits, so no resize is involved, and writes
nlp/gpu/testdata/paddleocr_image_ref.json: the prompt ids, the tile grid, the
first-step logits of the 256 highest-scoring tokens and the greedy answer.

Usage:
  PYTHONPATH=<deps> python scripts/golden_paddleocr_image.py \\
      PaddleOCR-VL-1.5.gguf PaddleOCR-VL-1.5-mmproj.gguf
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGUFReader, GGMLQuantizationType
from PIL import Image, ImageDraw, ImageFont
from transformers.models.paddleocr_vl.configuration_paddleocr_vl import PaddleOCRTextConfig
from transformers.models.paddleocr_vl.modeling_paddleocr_vl import PaddleOCRTextModel, PaddleOCRVLModel

sys.path.insert(0, os.path.dirname(__file__))
import golden_paddleocr_vision as V  # noqa: E402


def original_embeddings_forward(self, pixel_values, grid_thw=None, **kwargs):
    """PaddleOCR-VL's own position-table interpolation: bilinear, align_corners=False.

    Transformers before 5.27 samples the table with linspace (align_corners=True),
    which moves every logit by up to 1 on this image. Pinning the original keeps
    the fixture independent of the installed version.
    """
    _, n, c, p, _ = pixel_values.shape
    x = pixel_values.reshape(n, c, p, p).to(self.patch_embedding.weight.dtype)
    emb = self.patch_embedding(x).flatten(1)
    (_, h, w), = grid_thw.tolist()
    side = int(self.position_embedding.weight.shape[0] ** 0.5)
    table = self.position_embedding.weight.reshape(1, side, side, -1).permute(0, 3, 1, 2)
    pos = F.interpolate(table, size=(h, w), mode="bilinear", align_corners=False)
    return emb + pos.permute(0, 2, 3, 1).reshape(h * w, -1)


V.M.PaddleOCRVisionEmbeddings.forward = original_embeddings_forward

OUT = os.path.join(os.path.dirname(__file__), "..", "nlp", "gpu", "testdata")
# <|begin_of_sentence|>User: <|IMAGE_START|> ... <|IMAGE_END|>OCR:\nAssistant:\n, as llama.cpp tokenizes it.
PREFIX = [100273, 2969, 93963, 93919, 101305]
SUFFIX = [101306, 93972, 2497, 93963, 23, 92267, 93963, 23]
EOS = 2
TOP = 256
STEPS = 40


def decoder(path):
    reader = GGUFReader(path)
    meta = {f.name: f.contents() for f in reader.fields.values()}
    tensors = {t.name: t for t in reader.tensors}

    def tensor(name):
        t = tensors[name]
        data = np.asarray(t.data)
        if t.tensor_type == GGMLQuantizationType.BF16:
            data = (data.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        return torch.from_numpy(np.array(data, dtype=np.float32).reshape([int(s) for s in reversed(t.shape)])).double()

    layers = meta["paddleocr.block_count"]
    sections = meta["paddleocr.rope.dimension_sections"][:3]
    embed = tensor("token_embd.weight")
    cfg = PaddleOCRTextConfig(
        vocab_size=embed.shape[0], hidden_size=meta["paddleocr.embedding_length"],
        intermediate_size=meta["paddleocr.feed_forward_length"], num_hidden_layers=layers,
        num_attention_heads=meta["paddleocr.attention.head_count"],
        num_key_value_heads=meta["paddleocr.attention.head_count_kv"],
        head_dim=meta["paddleocr.attention.key_length"],
        rms_norm_eps=meta["paddleocr.attention.layer_norm_rms_epsilon"], use_bias=False,
        rope_parameters={"rope_type": "default", "rope_theta": meta["paddleocr.rope.freq_base"], "mrope_section": sections})
    cfg._attn_implementation = "eager"
    model = PaddleOCRTextModel(cfg).double().eval()
    state = {"embed_tokens.weight": embed, "norm.weight": tensor("output_norm.weight")}
    parts = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
             "attn_output": "self_attn.o_proj", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
             "ffn_down": "mlp.down_proj", "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}
    for i in range(layers):
        for g, h in parts.items():
            state[f"layers.{i}.{h}.weight"] = tensor(f"blk.{i}.{g}.weight")
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected and all("rotary" in k for k in missing), (missing, unexpected)
    return model, tensor("output.weight")


def positions(rows, gx, gy):
    """3 x rows positions of the prompt plus generated text, via the native get_rope_index."""
    ids = PREFIX + [0] * (gx * gy) + SUFFIX + [0] * (rows - len(PREFIX) - gx * gy - len(SUFFIX))
    types = [0] * len(PREFIX) + [1] * (gx * gy) + [0] * (rows - len(PREFIX) - gx * gy)
    holder = type("Holder", (), {})()
    holder.config = type("Config", (), {"vision_config": type("VisionConfig", (), {"spatial_merge_size": 2})()})()
    holder.get_vision_position_ids = lambda *a, **k: PaddleOCRVLModel.get_vision_position_ids(holder, *a, **k)
    pos, _ = PaddleOCRVLModel.get_rope_index(holder, torch.tensor([ids]), torch.tensor([types]),
                                            image_grid_thw=torch.tensor([[1, 2 * gy, 2 * gx]]))
    return pos


def main(model_path, mmproj_path):
    img = Image.new("RGB", (756, 168), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=40)  # Aileron, CC0
    for i, line in enumerate(["Invoice No. 1968", "Total: 42.50 EUR"]):
        draw.text((20, 24 + 60 * i), line, fill="black", font=font)
    os.makedirs(OUT, exist_ok=True)
    img.save(os.path.join(OUT, "paddleocr_line.png"))
    rgb = np.asarray(img, dtype=np.uint8)
    gx, gy = rgb.shape[1] // 28, rgb.shape[0] // 28

    vision, projector = V.load_real(mmproj_path, torch.float64)
    rows = torch.from_numpy(V.project(vision, projector, rgb))
    model, head = decoder(model_path)
    emb = model.embed_tokens.weight
    x = torch.cat([emb[PREFIX], rows, emb[SUFFIX]])
    out, first = [], None
    with torch.no_grad():
        for _ in range(STEPS):
            pos = positions(x.shape[0], gx, gy)
            logits = head @ model(inputs_embeds=x[None], position_ids=pos).last_hidden_state[0, -1]
            if first is None:
                first = logits.numpy()
            token = int(torch.argmax(logits))
            out.append(token)
            if token == EOS:
                break
            x = torch.cat([x, emb[[token]]])
    top = np.argsort(-first, kind="stable")[:TOP]
    with open(os.path.join(OUT, "paddleocr_image_ref.json"), "w") as f:
        json.dump({"prefix": PREFIX, "suffix": SUFFIX, "grid": [gx, gy], "eos": EOS,
                   "top_ids": top.tolist(), "top_logits": [round(float(v), 6) for v in first[top]],
                   "greedy": out}, f)
    print("grid", gx, gy, "greedy", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
