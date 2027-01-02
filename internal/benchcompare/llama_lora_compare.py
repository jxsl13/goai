"""Adapter-only AdamW on six Llama blocks with cached frozen projections."""

import sys

import torch
import torch.nn.functional as F

from llama_step_compare import run_trials
from optim_mixed_compare import DTYPES


def fixture(dtype, first, mode):
    storage = DTYPES[dtype]
    dt = storage if mode == "native" else torch.float32
    rows, dim, vocab, width = 128, 128, 4096, 32
    layers, rank, kept = 6, 8, 16

    def matrix(i, h, w):
        idx = torch.arange(h * w).view(h, w)
        return (((73 * idx + 11 * i) % 251 - 125).float() / 2048).to(storage).to(dt)

    table = matrix(0, vocab, dim)
    base, adapters, trainable = [], [], []
    for layer in range(layers):
        i = 1 + layer * 9
        weights = [matrix(i + j, dim, d) for j, d in enumerate((128, 64, 64, 128), 1)]
        base.append((*weights, matrix(i + 6, dim, 384), matrix(i + 7, dim, 384),
                     matrix(i + 8, 384, dim)))
        pairs = []
        if layer >= first:
            for w in weights:
                a = matrix(100 + len(trainable), dim, rank).requires_grad_()
                b = matrix(101 + len(trainable), rank, w.shape[1]).requires_grad_()
                trainable.extend((a, b))
                pairs.append((a, b))
        adapters.append(pairs)
    out = matrix(2 + layers * 9, dim, vocab)
    tokens = (torch.arange(rows + 1) * 73 + 11) % vocab
    freq = 10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
    angle = torch.arange(rows).view(rows, 1, 1) * freq
    c, s = angle.cos().to(dt), angle.sin().to(dt)
    gamma = torch.ones(dim, dtype=dt)

    def norm(x):
        return F.rms_norm(x, (dim,), gamma, eps=1e-5)

    def rotate(x):
        lo, hi = x.view(rows, -1, width).chunk(2, dim=-1)
        y = torch.cat((torch.addcmul(lo * c, hi, s, value=-1),
                       torch.addcmul(hi * c, lo, s)), dim=-1)
        return y.transpose(0, 1).unsqueeze(0)

    def block(x, layer, saved=None):
        weights = base[layer]
        pairs = adapters[layer]

        def project(x, i):
            y = saved[i + 1] if saved is not None and i < 3 else x @ weights[i]
            if pairs:
                a, b = pairs[i]
                y = torch.add(y, (x @ a) @ b, alpha=2)
            return y

        h = norm(x) if saved is None else saved[0]
        q, k = rotate(project(h, 0)), rotate(project(h, 1))
        v = project(h, 2).view(rows, 2, width).transpose(0, 1).unsqueeze(0)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        a = attn.squeeze(0).transpose(0, 1).reshape(rows, dim)
        if layer == layers - 1:
            a, x = a[-kept:], x[-kept:]
        x = x + project(a, 3)
        h = norm(x)
        return x + (F.silu(h @ weights[4]) * (h @ weights[5])) @ weights[6]

    with torch.no_grad():
        cached = F.embedding(tokens[:-1], table)
        for layer in range(first):
            cached = block(cached, layer)
        h = norm(cached)
        saved = (h, *(h @ w for w in base[first][:3]))
    opt = torch.optim.AdamW(trainable, lr=0.001, weight_decay=0.01, eps=1e-4, fused=True)

    def step():
        opt.zero_grad(set_to_none=True)
        x = block(cached, first, saved)
        for layer in range(first + 1, layers):
            x = block(x, layer)
        loss = F.cross_entropy(norm(x) @ out, tokens[-kept:])
        loss.backward()
        opt.step()
        return loss.detach()

    return step


if __name__ == "__main__":
    binary, *pilot = sys.argv[1:]
    arms = [("fresh", binary), ("prepare", binary), ("reuse", binary),
            ("native", None), ("fp32", None)]
    if pilot:
        arms.insert(2, ("pilot", pilot[0]))
    run_trials(arms, "BenchmarkLlamaLoRA", {"fresh": "Fresh", "prepare": "Prepare"},
               "Reuse", 4, fixture)
