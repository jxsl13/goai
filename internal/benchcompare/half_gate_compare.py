"""Compare CPU half activations and gated gradients after warmup."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case):
    kind, dtype, shape = case.split("-")
    rows, cols = map(int, shape.split("x"))
    index = torch.arange(rows * cols).view(rows, cols)

    def values(offset):
        return (((index * 73 + offset) % 65521 - 32760).float() / 8192).to(DTYPES[dtype])

    train = kind in ("SwiGLU", "GEGLU")
    x = values(0).requires_grad_(train)
    up = values(10003).requires_grad_(train)
    grad = values(22211)
    fn = torch.nn.functional.silu if kind in ("SiLU", "SwiGLU") else torch.nn.functional.gelu

    def estimate():
        y = fn(x)
        if train:
            return torch.autograd.grad(y * up, (x, up), grad)
        return y

    return estimate


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("ref", before), ("after", after), ("torch", None)]
    if pilot:
        arms.insert(1, ("scalar", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 4
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        fn = fixture(case)
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkHalfGate$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 24 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
