"""Compare weight averaging, initialization and export on identical CPU fixtures."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, mode):
    name, phase = case.split("/")
    dt, shape, layout = name.split("-")
    rows, cols = map(int, shape.split("x"))
    if layout == "offset":
        rows += 1
    idx = torch.arange(rows * cols).view(rows, cols)

    def values(offset):
        x = (((idx + offset) % 251 - 125).float() / 256).to(DTYPES[dt])
        if layout == "transpose":
            return x.t()
        if layout == "offset":
            return x[1:]
        return x

    p, q = values(0), values(13)
    dtype = p.dtype if mode == "native" else torch.float64

    def init():
        return p.to(dtype, copy=True, memory_format=torch.contiguous_format)

    if phase == "Init":
        return init
    avg = init()
    if phase == "Export":
        avg.mul_(.999).add_(q, alpha=1 - .999)
        return lambda: avg.to(p.dtype, copy=True)
    if phase == "SWA":
        avg.zero_()
    delta = torch.empty_like(avg)
    count = 0

    def run():
        nonlocal p, q, count
        p, q = q, p
        count += 1
        if mode == "native":
            avg.lerp_(p, 1 - .999 if phase == "EMA" else 1 / count)
        elif phase == "EMA":
            avg.mul_(.999).add_(p, alpha=1 - .999)
        else:
            torch.sub(p, avg, out=delta)
            avg.add_(delta.div_(count))

    return run


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("fp64", None), ("native", None)]
    if pilot:
        arms.insert(1, ("tile", pilot[0]))
    if len(pilot) > 1:
        arms.insert(2, ("vector", pilot[1]))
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
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkTrainingAverage$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/", 1)[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 28 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
