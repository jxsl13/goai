"""Compare CPU one-shot gradients for channel scaling and residual training."""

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
    x.requires_grad_(kind != "Scale")
    weight.requires_grad_(kind in ("Scale", "Both"))
    inputs = tuple(t for t in (x, weight) if t.requires_grad)
    torch.manual_seed(42)

    def estimate():
        if kind == "Residual":
            mask = torch.empty((rows, 1), dtype=x.dtype).bernoulli_(.9).div_(.9)
            z = x + x * mask
        elif kind == "Dropout":
            z = torch.nn.functional.dropout(x, .1)
        else:
            z = x * weight
        return torch.autograd.grad(z, inputs, torch.ones_like(z))

    return estimate


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("torch", None)]
    if pilot:
        arms.insert(1, ("tile", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 8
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
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkMaskedVJP$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 40 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
