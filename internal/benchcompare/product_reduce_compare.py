"""Compare CPU channel gradients with explicit and unit cotangents."""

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
    idx = torch.arange(rows * cols).view(rows, cols)
    x = (((idx % 251) - 125).float() / 256).to(DTYPES[dtype])
    weight = torch.full((cols,), .75, dtype=x.dtype)
    grad = (((idx % 113) - 56).float() / 64).to(x.dtype)
    x.requires_grad_(kind == "Both")
    weight.requires_grad_()
    inputs = (x, weight) if kind == "Both" else (weight,)

    def estimate():
        z = x * weight
        return torch.autograd.grad(z, inputs, torch.ones_like(z) if kind == "Unit" else grad)

    return estimate


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("torch", None)]
    if pilot:
        arms.insert(1, ("tile", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 16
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
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkChannelProduct$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 36 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
