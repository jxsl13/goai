"""Compare diagonal Fisher and MAS estimation on eight CPU gradient lists."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case):
    kind, dtype, shape, layout = case.split("-")
    count, rows, cols = map(int, shape.split("x"))
    index = torch.arange(rows * cols).view(rows, cols)
    samples = []
    for s in range(8):
        dt = torch.bfloat16 if layout == "mixed" and s % 2 else DTYPES[dtype]
        row = []
        for i in range(count):
            x = (((index + s * 11 + i) % 251 - 125).float() / 256).to(dt)
            row.append(x.t() if layout == "transpose" else x)
        samples.append(row)

    def estimate(mode):
        out = [torch.zeros((rows, cols), dtype=DTYPES[dtype]) for _ in range(count)]
        for row in samples:
            if mode == "foreach":
                if kind == "Fisher":
                    torch._foreach_addcmul_(out, row, row)
                else:
                    torch._foreach_add_(out, torch._foreach_abs(row))
                continue
            for dst, x in zip(out, row):
                if mode == "fp64":
                    x = x.double()
                    work = dst.double()
                else:
                    work = dst
                if kind == "Fisher":
                    work.addcmul_(x, x)
                else:
                    work.add_(x.abs())
                if work is not dst:
                    dst.copy_(work)
        if mode == "foreach":
            torch._foreach_div_(out, len(samples))
        else:
            for dst in out:
                if mode == "fp64" and dst.dtype != torch.float64:
                    dst.copy_(dst.double().div_(len(samples)))
                else:
                    dst.div_(len(samples))
        return out

    return estimate


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("fp64", None),
            ("native", None), ("foreach", None)]
    if pilot:
        arms.insert(1, ("tile", pilot[0]))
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
                        fn(label)
                        ns = round(timeit.timeit(lambda: fn(label), number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkGradientImportance$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 14 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
