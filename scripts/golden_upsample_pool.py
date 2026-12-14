#!/usr/bin/env python3
"""Upsampling, padded pooling and BatchNorm-folding torch-parity golden.

Exports the fixture for nn.Upsample2D / ops.Upsample2D (backend.OpUpsample2D),
padded nn.MaxPool2D / nn.AvgPool2D (backend.PoolAttrs.Pad) and nn.FoldBatchNorm
against torch.nn.functional. These are the decoder and stem layers of
segmentation-models-pytorch U-Nets and ResNet backbones.

Every case runs in float64. Forward outputs and input gradients are stored. The
gradients come from out.backward(g) with a fixed random upstream g.

Writes:
  nn/testdata/upsample_pool_torch.npz
    x                       shared input [2,3,5,7]
    up_<mode>_<h>x<w>       F.interpolate(x, size=(h,w), mode) (bilinear: align_corners=False)
    g_up_<mode>_<h>x<w>     upstream gradient for that case
    dx_up_<mode>_<h>x<w>    x.grad
    <max|avg>_k<k>s<s>p<p>  F.max_pool2d / F.avg_pool2d(count_include_pad=True)
    g_..., dx_...           as above
    bn_x, bn_w, bn_b, bn_gamma, bn_beta, bn_mean, bn_var, bn_y
                            y = batch_norm(conv2d(x, w, b, padding=1), eval, eps=1e-5)

Run:
  .venv/bin/python scripts/golden_upsample_pool.py
"""

import os

import numpy as np
import torch
import torch.nn.functional as F

torch.manual_seed(1968)
out = {}
x = torch.randn(2, 3, 5, 7, dtype=torch.float64)
out["x"] = x


def case(name, fn):
    xi = x.clone().requires_grad_(True)
    y = fn(xi)
    g = torch.randn_like(y)
    y.backward(g)
    out[name] = y.detach()
    out["g_" + name] = g
    out["dx_" + name] = xi.grad


for mode in ("nearest", "bilinear"):
    for h, w in ((10, 14), (7, 9), (3, 4), (5, 7)):
        kw = {"align_corners": False} if mode == "bilinear" else {}
        case(f"up_{mode}_{h}x{w}", lambda t: F.interpolate(t, size=(h, w), mode=mode, **kw))

for k, s, p in ((3, 2, 1), (2, 2, 1), (3, 1, 1), (2, 2, 0)):
    case(f"max_k{k}s{s}p{p}", lambda t: F.max_pool2d(t, k, s, p))
    case(f"avg_k{k}s{s}p{p}", lambda t: F.avg_pool2d(t, k, s, p, count_include_pad=True))

bx = torch.randn(2, 3, 6, 5, dtype=torch.float64)
bw = torch.randn(4, 3, 3, 3, dtype=torch.float64)
bb = torch.randn(4, dtype=torch.float64)
gamma = torch.randn(4, dtype=torch.float64)
beta = torch.randn(4, dtype=torch.float64)
mean = torch.randn(4, dtype=torch.float64)
var = torch.rand(4, dtype=torch.float64) + 0.1
y = F.batch_norm(F.conv2d(bx, bw, bb, padding=1), mean, var, gamma, beta, training=False, eps=1e-5)
out.update(bn_x=bx, bn_w=bw, bn_b=bb, bn_gamma=gamma, bn_beta=beta, bn_mean=mean, bn_var=var, bn_y=y)

path = os.path.join(os.path.dirname(__file__), "..", "nn", "testdata", "upsample_pool_torch.npz")
np.savez(path, **{k: v.detach().numpy() for k, v in out.items()})
print("wrote", os.path.normpath(path), len(out), "arrays, torch", torch.__version__)
