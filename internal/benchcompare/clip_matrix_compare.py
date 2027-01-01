"""Compare one norm and one fresh contiguous clipped read, CPU only."""

import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, mode):
    dtype, shape, layout = case.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    grad = ((idx % 239 - 119).float() / 1024).to(DTYPES[dtype])
    if layout == "transpose":
        grad = grad.t()

    def clip():
        values = grad.double() if mode == "fp64" else grad
        norm = torch.linalg.vector_norm(values).item()
        if norm <= 1:
            return grad, norm
        out = torch.empty(values.shape, dtype=values.dtype)
        torch.mul(values, 1 / norm, out=out)
        return out.to(grad.dtype), norm

    return clip


def main():
    before, after, *pilot = sys.argv[1:]
    arms = [("before", before), ("after", after), ("fp64", None), ("native", None)]
    if pilot:
        arms.insert(1, ("tile", pilot[0]))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    steps = 24
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        fn = fixture(case, label)
                        result, norm = fn()
                        assert norm > 1 and result.is_contiguous()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkClipMatrix$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 12 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
