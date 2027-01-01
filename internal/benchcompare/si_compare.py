"""Compare SI path accumulation and task boundaries on identical CPU fixtures."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, mode):
    name, phase = case.split("/")
    pd, gd, shape, *layout = name.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols)

    def values(dtype, offset, transpose=False):
        x = (((idx + offset) % 251 - 125).float() / 256).to(DTYPES[dtype])
        return x.view(cols, rows).t() if transpose else x.view(rows, cols)

    p, q = values(pd, 0), values(pd, 1)
    g = values(gd, 13, bool(layout))
    dtype = torch.float64 if mode == "fp64" else p.dtype

    def init():
        ref = p.to(dtype, copy=True)
        return ref, ref.clone(), torch.zeros_like(ref), torch.zeros_like(ref)

    if phase == "Init":
        return init
    ref, prev, omega, importance = init()
    delta = torch.empty_like(ref)

    def run():
        nonlocal p, q
        p, q = q, p
        if phase == "Step":
            torch.sub(p, prev, out=delta)
            omega.addcmul_(g, delta, value=-1)
        else:
            torch.sub(p, ref, out=delta)
            delta.square_().add_(0.1)
            importance.addcdiv_(omega, delta)
            omega.zero_()
            ref.copy_(p)
        prev.copy_(p)

    return run


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("fp64", None), ("native", None)]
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
                        fn = fixture(case, label)
                        fn()
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkSITraining$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/", 1)[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 15 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
