"""Time half matrix multiplication and complete three-projection SwiGLU training."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, mode):
    kind, dtype, size = case.split("-")
    m, k, n = map(int, size.split("x"))
    dt = DTYPES[dtype]
    train = kind == "Training"

    def values(rows, cols, offset):
        index = torch.arange(rows * cols).view(rows, cols)
        return (((index * 73 + offset) % 251 - 125).float() / 2048).to(dt)

    x = values(m, k, 0).requires_grad_(train)
    grad = values(m, k, 41)
    gate = values(k, n, 11).requires_grad_(train)
    up = values(k, n, 37).requires_grad_(train)
    down = values(n, k, 79).requires_grad_(train)

    def product(a, b):
        if mode == "fp64":
            return (a.double() @ b.double()).to(dt)
        if mode == "fp32":
            return (a.float() @ b.float()).to(dt)
        return a @ b

    def estimate():
        z = product(x, gate)
        if kind == "MatMul":
            return z
        y = product(torch.nn.functional.silu(z) * product(x, up), down)
        if train:
            return torch.autograd.grad(y, (gate, up, down, x), grad)
        return y

    return estimate


def main():
    if len(sys.argv) not in (2, 4, 5):
        raise SystemExit("usage: half_projection_compare.py [before store | panel neon packed] after")
    labels = ("before", "store") if len(sys.argv) == 4 else ("panel", "neon", "packed")
    arms = list(zip(labels, sys.argv[1:-1]))
    arms.extend([("after", sys.argv[-1]), ("fp64", None),
                 ("fp32", None), ("native", None)])
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 3
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        fn = fixture(case, label)
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkHalfProjection$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 18 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
