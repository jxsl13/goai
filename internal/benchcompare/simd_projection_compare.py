"""Compare pure Go SIMD FP32 projections and full SwiGLU forward/backward."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from half_projection_compare import fixture as training_fixture


def fixture(case):
    benchmark, name = case.split("/")
    if benchmark == "BenchmarkSwiGLUWorkspace":
        return training_fixture("Training-" + name.split("-", 1)[1], "native")
    layout, shape = name.split("-")
    m, k, n = map(int, shape.split("x"))

    def operand(rows, cols, transposed):
        x = ((torch.arange(rows * cols) % 251 - 125).float() / 256)
        if transposed:
            return x.view(cols, rows).t()
        return x.view(rows, cols)

    x = operand(m, k, layout == "left")
    w = operand(k, n, layout == "right")
    dst = torch.empty(m, n)
    return lambda: torch.mm(x, w, out=dst)


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("torch", None)]
    if pilot:
        arms.insert(1, ("wide", pilot[0]))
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
                    [binary, "-test.run=^$",
                     "-test.bench=^Benchmark(ProjectionLayout|SwiGLUWorkspace)$/^(dense|left|right|Training-f32|Workspace-f32)-",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 42 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
