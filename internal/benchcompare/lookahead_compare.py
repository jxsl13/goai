"""Interleave GoAI Lookahead with PyTorch's eager tensor operations."""
import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, native):
    kind, pd, gd, shape = case.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    p = ((idx % 251 - 125).float() / 256).to(DTYPES[pd])
    dtype = p.dtype if native else torch.float64
    if kind == "init":
        return lambda: p.to(dtype=dtype, copy=True)

    slow = p.to(dtype=dtype, copy=True)
    w = p if p.dtype == dtype else torch.empty_like(slow)
    if kind == "sync":
        p.fill_(-0.25)
    else:
        g = ((idx % 239 - 119).float() / 1024).to(DTYPES[gd])
        w.grad = g if g.dtype == dtype else torch.empty_like(w)
        opt = torch.optim.AdamW([w], lr=1 / 1024, weight_decay=0.01, fused=True)

    def step():
        if kind == "cycle":
            for _ in range(5):
                if w is not p:
                    w.copy_(p)
                if w.grad is not g:
                    w.grad.copy_(g)
                opt.step()
                if w is not p:
                    p.copy_(w)
        # Interpolate from the rounded fast weights, including step five.
        if w is not p:
            w.copy_(p)
        slow.lerp_(w, 0.5)
        p.copy_(slow)
        return p

    return step


def main():
    before, tiled, after = sys.argv[1:]
    arms = [("before", before), ("tiled", tiled), ("after", after), ("torch", None), ("native", None)]
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(("threads", "round", "implementation", "case", "ns_per_op",
                  "bytes_per_op", "allocs_per_op"))
    count = 6
    for threads in (1, 8):
        torch.set_num_threads(threads)
        cases = []
        for trial in range(1, 9):
            for label, binary in arms[::1 if trial % 2 else -1]:
                if binary is None:
                    for case in cases:
                        step = fixture(case, label == "native")
                        step()
                        ns = round(timeit.timeit(step, number=count) * 1e9 / count)
                        out.writerow((threads, trial, label, case, ns, "", ""))
                    continue
                lines = subprocess.check_output(
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkLookaheadPrecision$",
                     f"-test.benchtime={count}x", "-test.benchmem"], cwd="nn",
                    text=True, env=dict(os.environ, GOMAXPROCS=str(threads)))
                seen = []
                for line in lines.splitlines():
                    if line.startswith("Benchmark"):
                        name, _, ns, _, size, _, allocs, *_ = line.split()
                        case = name.split("/")[1].removesuffix(f"-{threads}")
                        seen.append(case)
                        out.writerow((threads, trial, label, case, ns, size, allocs))
                assert seen and (not cases or cases == seen)
                cases = seen
                sys.stdout.flush()


if __name__ == "__main__":
    main()
