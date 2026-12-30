"""Interleave BenchmarkMixedOptimizerStep with PyTorch CPU, FP64 updates.

Run from the root with absolute paths to baseline, tiled and final nn
test binaries. The second binary can be omitted for a two-way Go run.
"""

import csv
import os
import subprocess
import sys
import timeit

import torch

DTYPES = {"f32": torch.float32, "f64": torch.float64,
          "f16": torch.float16, "bf16": torch.bfloat16}


def fixture(name):
    kind, pd, gd, shape, *layout = name.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    p = ((idx % 251 - 125).float() / 256).to(DTYPES[pd])
    g = ((idx % 239 - 119).float() / 1024).to(DTYPES[gd])
    if layout:
        g = g.t()

    # PyTorch's fused optimizers bind state precision to parameter
    # precision. Reuse FP64 work buffers and round back after every step.
    w = p if pd == "f64" else torch.empty_like(p, dtype=torch.float64)
    lr = 1 / 1024
    if kind == "lion":
        m = torch.zeros_like(w)
        direction = torch.empty_like(w)
    elif kind != "sgd":
        w.grad = torch.empty_like(w)
        if kind == "adamw":
            opt = torch.optim.AdamW([w], lr=lr, weight_decay=0.01, fused=True)
        else:
            opt = torch.optim.SGD([w], lr=lr, momentum=0.9, fused=True)

    def step():
        if w is not p:
            w.copy_(p)
        if kind == "lion":
            torch.mul(m, 0.9, out=direction)
            direction.add_(g, alpha=1 - 0.9).sign_().add_(w, alpha=0.01)
            w.add_(direction, alpha=-lr)
            m.mul_(0.99).add_(g, alpha=1 - 0.99)
        elif kind == "sgd":
            w.add_(g, alpha=-lr)
        else:
            w.grad.copy_(g)
            opt.step()
        if w is not p:
            p.copy_(w)
        return p

    return step


def main():
    variants = ("before", "after") if len(sys.argv) == 3 else ("before", "tiled", "after")
    binaries = dict(zip(variants, sys.argv[1:], strict=True))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    print(torch.__version__, file=sys.stderr)
    for threads in (8, 1):
        torch.set_num_threads(threads)
        for trial in range(1, 8):
            cases = []
            for label, binary in binaries.items():
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkMixedOptimizerStep$",
                     "-test.benchtime=6x", f"-test.cpu={threads}", "-test.benchmem"],
                    cwd="nn", text=True, env=dict(os.environ, GOMAXPROCS=str(threads)),
                )
                names = []
                for line in lines.splitlines():
                    if line.startswith("BenchmarkMixedOptimizerStep/"):
                        bench, _, ns, _, size, *_ = line.split()
                        name = bench.split("/")[1].removesuffix(f"-{threads}")
                        names.append(name)
                        out.writerow((threads, trial, label, name, ns, size))
                assert names and (not cases or cases == names)
                cases = names
            for name in cases:
                step = fixture(name)
                step()
                ns = round(timeit.timeit(step, number=6) * 1e9 / 6)
                out.writerow((threads, trial, "torch", name, ns, ""))
            sys.stdout.flush()


if __name__ == "__main__":
    main()
