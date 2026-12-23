#!/usr/bin/env python3
"""Golden fixtures for vision.RTDETR (RT-DETR-v2 object detection).

Runs transformers' native RTDetrV2ForObjectDetection in float64 in eval mode.
State dicts are written with the checkpoint names of the published detector
(transformers 4.49 layout: encoder.encoder, fc1/fc2, out_proj), which is what
GoAI loads.

Writes, under vision/testdata/:
  rtdetr_tiny.safetensors  a random-weight RT-DETR-v2 with the real layout:
                           ResNet-vd bottleneck backbone, hybrid encoder,
                           3-level deformable decoder with box refinement
  rtdetr_tiny_ref.npz      pixels [1,3,96,128] and the reference logits,
                           boxes, encoder outputs and selected queries
and, when the real detector directory is given:
  rtdetr_page.png          a rendered 640x640 comic page
  rtdetr_page_ref.npz      the real model's logits and boxes for that page

Usage:
  PYTHONPATH=<deps> python scripts/golden_rtdetr.py [ogkalu/comic-text-and-bubble-detector dir]
"""
import os
import re
import sys

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import RTDetrV2Config, RTDetrV2ForObjectDetection

OUT = os.path.join(os.path.dirname(__file__), "..", "vision", "testdata")


def checkpoint_name(name):
    """transformers 5 parameter name -> published checkpoint name, or None for aliases."""
    if name.startswith(("bbox_embed.", "class_embed.")):
        return None  # tied to model.decoder.{bbox,class}_embed
    name = name.replace("model.encoder.aifi.", "model.encoder.encoder.")
    name = name.replace(".mlp.fc", ".fc").replace("self_attn.o_proj", "self_attn.out_proj")
    return name


def checkpoint_state(model):
    state = {}
    for k, v in model.state_dict().items():
        name = checkpoint_name(k)
        if name is not None:
            state[name] = v.detach().clone().contiguous()
    return state


def run(model, pixels):
    with torch.no_grad():
        out = model(pixel_values=pixels, output_hidden_states=True)
    return out


def tiny():
    torch.manual_seed(1989)
    backbone = {"model_type": "rt_detr_resnet", "embedding_size": 16, "hidden_sizes": [16, 24, 32, 40],
                "depths": [1, 2, 1, 1], "layer_type": "bottleneck", "hidden_act": "relu",
                "out_features": ["stage2", "stage3", "stage4"], "out_indices": [2, 3, 4]}
    cfg = RTDetrV2Config(backbone_config=backbone, d_model=32, encoder_hidden_dim=32, encoder_in_channels=[24, 32, 40],
                         encoder_attention_heads=4, encoder_ffn_dim=48, encoder_layers=1,
                         decoder_attention_heads=4, decoder_ffn_dim=48, decoder_layers=2, decoder_in_channels=[32, 32, 32],
                         num_queries=20, decoder_n_points=4, decoder_n_levels=3, num_feature_levels=3,
                         num_labels=3, num_denoising=0, decoder_offset_scale=0.5, anchor_image_size=None)
    model = RTDetrV2ForObjectDetection(cfg).double().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 1 and ("norm" in name and name.endswith("weight")):
                p.copy_(1 + 0.2 * torch.randn_like(p))
            else:
                p.copy_(0.3 * torch.randn_like(p))
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.copy_(0.1 * torch.randn_like(b))
            elif name.endswith("running_var"):
                b.copy_(0.5 + torch.rand_like(b))
    state = checkpoint_state(model)
    save_file({k: v for k, v in state.items()}, os.path.join(OUT, "rtdetr_tiny.safetensors"))
    pixels = torch.rand(1, 3, 96, 128, dtype=torch.float64)
    out = run(model, pixels)
    enc = out.encoder_last_hidden_state
    np.savez_compressed(os.path.join(OUT, "rtdetr_tiny_ref.npz"), pixels=pixels.numpy(),
                        logits=out.logits.numpy(), boxes=out.pred_boxes.numpy(),
                        enc0=enc[0].numpy(), enc1=enc[1].numpy(), enc2=enc[2].numpy(),
                        init_boxes=out.init_reference_points.numpy() if hasattr(out, "init_reference_points") and out.init_reference_points is not None else np.zeros(0),
                        enc_topk_logits=out.enc_topk_logits.numpy())
    print("tiny: logits", tuple(out.logits.shape), "checkpoint tensors", len(state))


def page():
    from PIL import Image, ImageDraw, ImageFont

    img = Image.new("RGB", (640, 640), "white")
    d = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=22)
    d.rectangle((8, 8, 631, 300), outline="black", width=4)
    d.rectangle((8, 316, 631, 631), outline="black", width=4)
    for box, lines in [((40, 30, 300, 150), ["Where are you", "going?"]), ((340, 150, 610, 280), ["To the station!", "I'm late!"]),
                       ((60, 360, 330, 480), ["Wait for me!"])]:
        d.ellipse(box, outline="black", fill="white", width=3)
        cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        for i, line in enumerate(lines):
            w = d.textlength(line, font=font)
            d.text((cx - w / 2, cy - 14 * len(lines) + 28 * i), line, fill="black", font=font)
    d.text((420, 560), "BOOM", fill="black", font=ImageFont.load_default(size=48))
    d.line((380, 420, 600, 520), fill="black", width=3)
    return img


def real(path):
    model = RTDetrV2ForObjectDetection.from_pretrained(path).double().eval()
    img = page()
    img.save(os.path.join(OUT, "rtdetr_page.png"))
    pixels = torch.tensor(np.asarray(img, dtype=np.float64) / 255.0).permute(2, 0, 1)[None]
    out = run(model, pixels)
    np.savez_compressed(os.path.join(OUT, "rtdetr_page_ref.npz"), logits=out.logits.numpy(), boxes=out.pred_boxes.numpy())
    scores = torch.sigmoid(out.logits)[0]
    best = scores.max(-1)
    keep = best.values > 0.5
    print("page:", int(keep.sum()), "detections above 0.5:")
    for s, c, b in zip(best.values[keep], best.indices[keep], out.pred_boxes[0][keep]):
        print(f"  {model.config.id2label[int(c)]:12s} {float(s):.3f} {[round(float(v) * 640) for v in b]}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    tiny()
    if len(sys.argv) > 1:
        real(sys.argv[1])
