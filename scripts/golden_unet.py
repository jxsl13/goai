#!/usr/bin/env python3
"""segmentation-models-pytorch U-Net parity golden for vision.UNet.

Two fixtures, both produced by segmentation_models_pytorch.Unet itself:

1. vision/testdata/unet_tiny.safetensors + unet_tiny_torch.npz
   A ResNet-18 U-Net cut to encoder_depth=3 with decoder_channels=(32, 16, 8) and
   two classes. Weights and BatchNorm statistics are random but rounded to
   float16-exact values from a small set (conv weights k/8 scaled by a power of two near 1/sqrt(fan_in)) so the file stays
   small and compresses well in git; the reference runs in float64 on exactly those
   values. Covers the stem, max pooling, a strided block with a downsample branch,
   upsampling to skip sizes, concatenation, and the segmentation head.
   Arrays: x [1,3,40,72], logits [1,2,40,72].

2. vision/testdata/textmask_torch.npz (only when the real model is present)
   TareHimself/comic-text-mask (MIT, revision ebd37f1a) in float32 on a fixed
   uint8 image, preprocessed as its model card says: /255, ImageNet mean/std.
   Arrays: x [1,3,96,128] (normalized), logits [1,1,96,128].

Run (segmentation-models-pytorch 0.6.0, timm, torchvision importable):
  .venv/bin/python scripts/golden_unet.py [path/to/comic-text-mask.safetensors]
"""

import os
import sys

import numpy as np
import torch
import segmentation_models_pytorch as smp
from safetensors.torch import load_file, save_file

here = os.path.join(os.path.dirname(__file__), "..", "vision", "testdata")
torch.manual_seed(1968)

tiny = smp.Unet(encoder_name="resnet18", encoder_depth=3, encoder_weights=None,
                decoder_channels=(32, 16, 8), classes=2).eval()
state = {}
with torch.no_grad():
    for name, t in tiny.state_dict().items():
        if t.dtype == torch.int64 or name.startswith(("encoder.layer3", "encoder.layer4", "encoder.fc")):
            continue  # depth 3 never runs layer3/layer4
        if name.endswith("running_var"):
            v = 0.5 + torch.randint(0, 64, t.shape) / 64
        elif name.endswith("running_mean") or name.endswith(".bias"):
            v = torch.randint(-32, 33, t.shape) / 64
        elif name.endswith("weight") and t.ndim == 1:  # BatchNorm gamma
            v = 0.5 + torch.randint(0, 64, t.shape) / 64
        else:
            fan_in = t[0].numel()
            scale = 2.0 ** -round(np.log2(np.sqrt(fan_in)))
            v = torch.randint(-8, 9, t.shape) / 8 * scale * 2
        state[name] = v.to(torch.float16)
tiny.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
save_file(state, os.path.join(here, "unet_tiny.safetensors"))
tiny = tiny.double()
x = torch.randn(1, 3, 40, 72, dtype=torch.float64)
with torch.no_grad():
    logits = tiny(x)
np.savez(os.path.join(here, "unet_tiny_torch.npz"), x=x.numpy(), logits=logits.numpy())
print("tiny:", sum(v.numel() for v in state.values()), "params", tuple(logits.shape))

if len(sys.argv) > 1:
    real = smp.Unet(encoder_name="resnet18", encoder_weights=None, classes=1,
                    decoder_channels=(256, 128, 64, 32, 16), decoder_interpolation="nearest").eval()
    real.load_state_dict(load_file(sys.argv[1]))
    g = torch.Generator().manual_seed(7)
    img = torch.randint(0, 256, (1, 3, 96, 128), generator=g, dtype=torch.uint8).float()
    img[:, :, 30:60, 20:110] = 255.0  # a white speech-bubble-like region
    img[:, :, 40:50, 30:100:4] = 0.0  # with dark vertical strokes
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    xr = (img / 255 - mean) / std
    with torch.no_grad():
        lr = real(xr)
    np.savez(os.path.join(here, "textmask_torch.npz"), x=xr.numpy(), logits=lr.numpy())
    print("textmask:", tuple(lr.shape), "text fraction", float((lr > 0).float().mean()))
