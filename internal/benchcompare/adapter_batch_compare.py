"""Time FP32 adapter updates with the same frozen inputs and base projections."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import timeit

import torch

from nf4_training_compare import load_base, matrix


def fixture(directory, case):
    kind, shape = case.split("-")
    m, d, r = map(int, shape.split("x"))
    x = matrix(m, d, 1)
    w = matrix(d, d, 1) if kind == "dense" else load_base(directory / f"d{d}-l0.nf4", d)()
    base = x @ w
    a = matrix(d, r, 3).requires_grad_()
    b = matrix(r, d, 5).requires_grad_()
    opt = torch.optim.AdamW([a, b], lr=0.001, weight_decay=0.01, fused=True)

    def update():
        opt.zero_grad(set_to_none=True)
        y = torch.add(base, (x @ a) @ b, alpha=2)
        y.backward(y.detach())
        opt.step()
        return y

    return update


def main():
    if sys.argv[1] == "--vector":
        directory, cpu, blas, new_cpu, new_blas, *pilots = sys.argv[2:]
        arms = [("cpu", "Before", cpu), ("blas", "Before", blas)]
        if pilots:
            pilot_cpu, pilot_blas = pilots
            arms += [("cpu", "Pilot", pilot_cpu), ("blas", "Pilot", pilot_blas)]
        arms += [("cpu", "After", new_cpu), ("blas", "After", new_blas)]
        steps = 128
    else:
        cpu, blas, directory = sys.argv[1:]
        arms = [(name, method, path) for name, path in (("cpu", cpu), ("blas", blas))
                for method in ("Fresh", "Prepare", "Reuse")]
        steps = 48
    arms.append(("torch", "Reuse", None))
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for name, method, path in arms[::1 if trial % 2 else -1]:
                label = name + "-" + method
                if path is None:
                    for case in cases:
                        fn = fixture(Path(directory), case)
                        fn()
                        ns = round(timeit.timeit(fn, number=steps) * 1e9 / steps)
                        assert fn().isfinite().all()
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                if method in ("Before", "Pilot", "After"):
                    method = "Reuse"
                lines = subprocess.check_output(
                    [path, "-test.run=^$", f"-test.bench=^BenchmarkPreparedAdapter$/^{name}$/^{method}$",
                     f"-test.benchtime={steps}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        bench, _, ns, _, size, _, allocs, *_ = line.split()
                        case = bench.split("/")[-1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert len(seen) == 4 and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
