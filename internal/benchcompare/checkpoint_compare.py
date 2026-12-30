"""Interleave GoAI and PyTorch CPU checkpointed adapter training steps.

Supply original and updated autograd test binaries, then the BLAS pair.
Run from the repository root. CSV goes to stdout.
"""

import csv
import os
import subprocess
import sys
import timeit

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def replay(fn, *inputs):
    return checkpoint(fn, *inputs, use_reentrant=False, preserve_rng_state=False)


def fixture(name):
    suite, case = name.split("/")
    size, mode, group = case.split("-")

    def matrix(r, d, k=127, denom=2048):
        return ((torch.arange(r * d, dtype=torch.int32) % k - k // 2).float() / denom).view(r, d)

    if suite == "IA3Training":
        r, d = map(int, size.split("x"))
        x = matrix(r, d, 251, 128).requires_grad_(group != "scale")
        scale = matrix(1, d, 127, 128).view(d).requires_grad_(group != "activation")
        cot = matrix(r, d, 239, 128)
        params = tuple(t for t in (x, scale) if t.requires_grad)

        def step():
            y = x * scale if mode == "plain" else replay(torch.mul, x, scale)
            return y, torch.autograd.grad(y, params, cot)

        return step

    d = 512
    table = matrix(32768, d).requires_grad_(group == "all")
    ids = torch.arange(int(size)) % 13
    w = matrix(d, d).requires_grad_(group != "adapter")
    a = matrix(d, 8).requires_grad_()
    b = matrix(8, d).requires_grad_()
    cot = torch.ones(int(size), d)
    params = tuple(t for t in (table, w, a, b) if t.requires_grad)

    def base(table, ids, w):
        x = F.embedding(ids, table)
        return x, F.silu(x @ w) + x

    def adapter(x, h, a, b):
        return h + (x @ a) @ b

    def block(table, ids, w, a, b):
        return adapter(*base(table, ids, w), a, b)

    def step():
        if mode == "plain":
            y = block(table, ids, w, a, b)
        elif mode == "whole":
            y = replay(block, table, ids, w, a, b)
        else:
            y = replay(adapter, *replay(base, table, ids, w), a, b)
        return y, torch.autograd.grad(y, params, cot)

    return step


def main():
    before, after, blas_before, blas_after = sys.argv[1:]
    torch.set_num_threads(8)
    print(torch.__version__, torch.get_num_threads(), "intra-op threads", file=sys.stderr)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("round", "implementation", "case", "ns_per_op", "bytes_per_op"))
    for trial in range(1, 9):
        cases = []
        variants = [("before", before), ("after", after),
                    ("blas-before", blas_before), ("blas-after", blas_after)]
        if trial % 2 == 0:
            variants.reverse()
        for label, binary in variants:
            bench_filter = "^BenchmarkBLASCheckpointAdapter$" if label.startswith("blas") else "^Benchmark(CheckpointAdapter|IA3Training)$"
            lines = subprocess.check_output(
                [binary, "-test.run=^$", f"-test.bench={bench_filter}",
                 "-test.benchtime=64x", "-test.cpu=8", "-test.benchmem"],
                cwd="autograd", text=True, env=dict(os.environ, GOMAXPROCS="8"),
            )
            names = []
            for line in lines.splitlines():
                if line.startswith("Benchmark"):
                    bench, _, ns, _, size, *_ = line.split()
                    name = bench.removeprefix("Benchmark").removeprefix("BLAS").removesuffix("-8")
                    names.append(name)
                    out.writerow((trial, label, name, ns, size))
            assert len(names) == (18 if label.startswith("blas") else 36)
            if not label.startswith("blas"):
                assert not cases or cases == names
                cases = names
        for name in cases:
            step = fixture(name)
            step()
            ns = round(timeit.timeit(step, number=64) * 1e9 / 64)
            out.writerow((trial, "torch", name, ns, ""))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
