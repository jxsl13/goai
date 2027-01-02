"""Compare inverted dropout, forward with backward, and DARE on CPU."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case):
    kind, dtype, shape, percent = case.split("-")
    rows, cols = map(int, shape.split("x"))
    rate = int(percent) / 100
    idx = torch.arange(rows * cols).view(rows, cols)
    x = (((idx % 251) - 125).float() / 256).to(DTYPES[dtype])
    tuned = torch.ones_like(x)
    if kind == "Backward":
        x.requires_grad_()
    torch.manual_seed(42)

    def estimate(mode):
        if kind == "DARE":
            if mode == "native":
                return x + torch.nn.functional.dropout(tuned - x, rate)
            base = x.double()
            delta = tuned.double() - base
            mask = torch.rand_like(base) >= rate
            return (base + torch.where(mask, delta * (1 / (1 - rate)), 0.)).to(x.dtype)
        if mode == "native":
            y = torch.nn.functional.dropout(x, rate)
        else:
            mask = (torch.rand_like(x, dtype=torch.float64) >= rate).to(x.dtype)
            y = x * mask.mul_(1 / (1 - rate))
        if kind == "Backward":
            return torch.autograd.grad(y, x, torch.ones_like(y))
        return y

    return estimate


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("explicit", None), ("native", None)]
    if pilot:
        arms.insert(1, ("serial", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 12
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        fn = fixture(case)
                        fn(label)
                        ns = round(timeit.timeit(lambda: fn(label), number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkTrainingMask$",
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
