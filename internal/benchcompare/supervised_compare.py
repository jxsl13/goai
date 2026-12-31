"""Interleave GoAI and eager PyTorch CPU supervised training benchmarks.

From the root pass absolute paths to the original and updated nlp test
binaries, then the updated nn CPU and BLAS binaries. Writes CSV to stdout.
"""

import csv
import os
import re
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F


def projected(name, select):
    match = re.fullmatch(r"n(\d+)-k(\d+)-tied(true|false)-frozen(true|false)", name)
    rows, keep = map(int, match.groups()[:2])
    tied, frozen = (flag == "true" for flag in match.groups()[2:])
    width, vocab = 128, 8192

    def matrix(r, c, k):
        a = torch.arange(r * c, dtype=torch.int32)
        return ((a % k - k // 2).float() / 1024).view(r, c)

    x = matrix(rows, width, 251).requires_grad_()
    w = matrix(vocab, width, 239) if tied else matrix(width, vocab, 239)
    params = (x,) if frozen else (x, w.requires_grad_())
    targets = (torch.arange(rows) * 71 + 3) % vocab
    targets[:rows - keep] = -100

    def step():
        h, labels = x, targets
        if select:
            ids = (targets != -100).nonzero().flatten()
            h, labels = x.index_select(0, ids), targets.index_select(0, ids)
        logits = h @ (w.t() if tied else w)
        loss = F.cross_entropy(logits, labels, ignore_index=-100)
        return loss, torch.autograd.grad(loss, params)

    return step


def model(name):
    kind, count = name.split("-")
    count = int(count)
    causal = kind == "coconut"
    length, d, vocab = 128, 64, 8192
    shapes = [(vocab, d), (length, d), (d,), (d,), *[(d, d)] * 4,
              (d,), (d,), (d, 4*d), (4*d,), (4*d, d), (d,), (d,), (d,), (d, vocab)]
    params = []
    for j, shape in enumerate(shapes):
        i = torch.arange(torch.Size(shape).numel(), dtype=torch.int32)
        p = ((i * 17 + j * 31) % 251 - 125).double() / 2048
        if j in (2, 8, 14):
            p += 1
        params.append(p.view(shape).requires_grad_())
    tok, pos, a, b, q, k, v, o, c, e, w1, b1, w2, b2, gamma, beta, head = params
    tokens = (torch.arange(length) * 37 + 3) % (vocab - 1)

    def hidden(x):
        h = F.layer_norm(x, (d,), a, b)

        def project(w):
            return (h @ w).view(1, -1, 4, 16).transpose(1, 2)

        y = F.scaled_dot_product_attention(project(q), project(k), project(v), is_causal=causal)
        x = x + y.transpose(1, 2).reshape(-1, d) @ o
        h = F.layer_norm(x, (d,), c, e)
        x = x + torch.addmm(b2, F.gelu(torch.addmm(b1, h, w1)), w2)
        return F.layer_norm(x, (d,), gamma, beta)

    if not causal:
        damaged = tokens.clone()
        damaged[::length // count] = vocab - 1

    def step():
        if causal:
            prefix = F.embedding(tokens[:120], tok) + pos[:120]
            if count:
                prefix = torch.cat((prefix, hidden(prefix)[-1:] + pos[120:121]))
            start = 120 + count
            x = torch.cat((prefix, F.embedding(tokens[start:-1], tok) + pos[start:-1]))
            states, labels = hidden(x)[start-1:], tokens[start:]
        else:
            keep = (damaged == vocab - 1).nonzero().flatten()
            states = hidden(F.embedding(damaged, tok) + pos).index_select(0, keep)
            labels = tokens.index_select(0, keep)
        # Diffusion t equals the masked fraction, so its multiplier is one.
        loss = F.cross_entropy(states @ head, labels)
        return loss, torch.autograd.grad(loss, params)

    return step


def main():
    old, new, cpu, blas = sys.argv[1:]
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads", file=sys.stderr)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    for trial in range(1, 9):
        arms = [("before", old, "nlp", "SupervisedTraining", ""),
                ("after", new, "nlp", "SupervisedTraining", "")]
        for label, binary, suite in (("cpu", cpu, "ProjectedLoss"),
                                     ("blas", blas, "BLASProjectedLoss")):
            for path in ("dense", "select"):
                arms.append((label + "-" + path, binary, "nn", suite, "/.*/^" + path + "$"))
        if trial % 2 == 0:
            arms.reverse()
        models, heads = [], []
        for label, binary, pkg, suite, suffix in arms:
            lines = subprocess.check_output(
                [binary, "-test.run=^$", f"-test.bench=^Benchmark{suite}$" + suffix,
                 "-test.benchtime=6x", "-test.cpu=8", "-test.benchmem"], cwd=pkg,
                text=True, env=dict(os.environ, GOMAXPROCS="8"),
            )
            cases = []
            for line in lines.splitlines():
                if line.startswith("Benchmark"):
                    bench, _, ns, _, size, *_ = line.split()
                    case = bench.removesuffix("-8").split("/")[1]
                    cases.append(case)
                    out.writerow((trial, label, case, ns, size))
            if pkg == "nlp":
                assert len(cases) == 5 and (not models or models == cases)
                models = cases
            else:
                assert len(cases) == 8 and (not heads or heads == cases)
                heads = cases
        for case in models + heads:
            paths = ["select"] if case in models else ["dense", "select"]
            if trial % 2 == 0:
                paths.reverse()
            for path in paths:
                step = model(case) if case in models else projected(case, path == "select")
                step()
                ns = round(timeit.timeit(step, number=6) * 1e9 / 6)
                out.writerow((trial, "torch-" + path, case, ns, ""))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
