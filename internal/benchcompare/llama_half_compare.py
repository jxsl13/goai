"""Warm Llama logits, token loss and every parameter gradient on CPU."""

import csv
import os
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F

from optim_mixed_compare import DTYPES


def fixture(case, mode, supervised=None, frozen=None):
    dtype, shape = case.split("-")
    rows, dim, vocab, layers = map(int, shape.split("x"))
    storage = DTYPES[dtype]
    dt = storage if mode == "native" else torch.float32
    params = []

    def weight(*shape):
        if len(shape) == 1:
            w = torch.ones(shape)
        else:
            index = torch.arange(shape[0] * shape[1]).reshape(shape)
            w = ((73 * index + 11 * len(params)) % 251 - 125).float() / 2048
        params.append(w.to(storage).to(dt).requires_grad_())
        return params[-1]

    table = weight(vocab, dim)
    hidden = 3 * dim
    blocks = [(weight(dim), weight(dim, dim), weight(dim, dim // 2),
               weight(dim, dim // 2), weight(dim, dim), weight(dim),
               weight(dim, hidden), weight(dim, hidden), weight(hidden, dim))
              for _ in range(layers)]
    norm, out = weight(dim), weight(dim, vocab)
    tokens = (torch.arange(rows + 1) * 73 + 11) % vocab
    width = dim // 4
    freq = 10000.0 ** (-torch.arange(0, width, 2, dtype=torch.float64) / width)
    angle = torch.arange(rows).view(rows, 1, 1) * freq
    c, s = angle.cos().to(dt), angle.sin().to(dt)

    def rotate(x):
        lo, hi = x.view(rows, -1, width).chunk(2, dim=-1)
        y = torch.cat((torch.addcmul(lo * c, hi, s, value=-1),
                       torch.addcmul(hi * c, lo, s)), dim=-1)
        return y.transpose(0, 1).unsqueeze(0)

    def apply_blocks(x, selected):
        for an, wq, wk, wv, wo, fn, gate, up, down in selected:
            a = F.rms_norm(x, (dim,), an, eps=1e-5)
            v = (a @ wv).view(rows, 2, width).transpose(0, 1).unsqueeze(0)
            attn = F.scaled_dot_product_attention(rotate(a @ wq), rotate(a @ wk), v,
                                                  is_causal=True, enable_gqa=True)
            x = x + attn.squeeze(0).transpose(0, 1).reshape(rows, dim) @ wo
            a = F.rms_norm(x, (dim,), fn, eps=1e-5)
            x = x + (F.silu(a @ gate) * (a @ up)) @ down
        return x

    cached = None
    trainable = params
    if frozen is not None:
        with torch.no_grad():
            cached = apply_blocks(F.embedding(tokens[:-1], table), blocks[:frozen])
        trainable = params[1 + 9 * frozen:]
    optimizer = None
    if supervised is not None:
        optimizer = torch.optim.AdamW(trainable, lr=0.001, weight_decay=0.01, eps=1e-4, fused=True)

    def run():
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        if cached is None:
            x = apply_blocks(F.embedding(tokens[:-1], table), blocks)
        else:
            x = apply_blocks(cached, blocks[frozen:])
            if frozen == layers:
                x = x[-supervised:]
        h = F.rms_norm(x, (dim,), norm, eps=1e-5)
        if optimizer is not None:
            loss = F.cross_entropy(h[-supervised:] @ out, tokens[-supervised:])
            loss.backward()
            optimizer.step()
            return loss.detach()
        loss = F.cross_entropy(h @ out, tokens[1:])
        return loss, torch.autograd.grad(loss, params)

    return run


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("native", None), ("fp32", None)]
    if pilot:
        arms.insert(1, ("pilot", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 4
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, path in arms[::1 if trial % 2 else -1]:
                if path is None:
                    for case in cases:
                        if not case.startswith("Train-"):
                            continue
                        fn = fixture(case.removeprefix("Train-"), label)
                        loss, grads = fn()
                        assert loss.isfinite() and all(g.isfinite().all() for g in grads)
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [path, "-test.run=^$", "-test.bench=^BenchmarkLlamaHalfTraining$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nlp",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 8 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
