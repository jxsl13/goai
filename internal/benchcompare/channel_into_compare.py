"""Compare CPU output reuse, taped scale gradients and dropout."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES
from mask_compare import fixture as mask_fixture
from product_reduce_compare import fixture as training_fixture


def fixture(case):
    phase, name = case.split("/")
    if phase == "BenchmarkTrainingMask":
        run = mask_fixture(name)
        return lambda: run("native")
    kind, dtype, shape = name.split("-")
    if kind == "Train":
        # PyTorch's out= arithmetic does not record autograd gradients.
        return training_fixture("Scale-" + dtype + "-" + shape)
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    x = (((idx % 251) - 125).float() / 256).to(DTYPES[dtype])
    scale = torch.full(x.shape if kind == "Mask" else (cols,), .75, dtype=x.dtype)
    dst = torch.empty_like(x)
    if kind == "Bias":
        return lambda: torch.add(x, scale, out=dst)
    return lambda: torch.mul(x, scale, out=dst)


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("torch", None)]
    if pilot:
        arms.insert(1, ("direct", pilot[0]))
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
                    [binary, "-test.run=^$", "-test.bench=^Benchmark(ChannelInto|TrainingMask)$/^(Scale|Mask|Bias|Train|Dropout)-",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 54 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
