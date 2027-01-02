"""Interleave CPU RMSNorm forward and both gradients, including output casts."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, mode):
    dtype, shape = case.split("-")
    rows, width = map(int, shape.split("x"))
    dt = DTYPES[dtype]

    def values(shape, offset):
        index = torch.arange(shape.numel()).reshape(shape)
        return (((index * 73 + offset) % 251 - 125).float() / 128).to(dt)

    x = values(torch.Size((rows, width)), 0).requires_grad_()
    g = values(torch.Size((width,)), 31).requires_grad_()
    up = values(x.shape, 11)

    def run():
        a, gamma, u = x, g, up
        if mode == "torch64":
            a, gamma, u = x.double(), g.double(), up.double()
        y = torch.nn.functional.rms_norm(a, (width,), gamma, eps=1e-5)
        dx, dg = torch.autograd.grad(y, (a, gamma), u)
        return y.to(dt), dx.to(dt), dg.to(dt)

    return run


def main():
    binary, *pilot = sys.argv[1:]
    arms = [("cast", binary), ("direct", binary), ("torch64", None), ("native", None)]
    if pilot:
        arms.insert(1, ("pilot", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 6
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, path in arms[::1 if trial % 2 else -1]:
                if path is None:
                    for case in cases:
                        fn = fixture(case, label)
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                method = "Cast" if label == "cast" else "Direct"
                lines = subprocess.check_output(
                    [path, "-test.run=^$", f"-test.bench=^BenchmarkHalfRMSNorm$/^{method}-",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removeprefix(method + "-").removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 6 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
