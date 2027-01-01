"""Interleave GoAI Sophia with PyTorch's eager tensor operations."""
import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, native):
    kind, pd, gd, shape, *layout = case.split("-")
    rows, cols = map(int, shape.split("x"))
    idx = torch.arange(rows * cols).view(rows, cols)
    p = ((idx % 251 - 125).float() / 256).to(DTYPES[pd])
    g = ((idx % 239 - 119).float() / 1024).to(DTYPES[gd])
    if layout:
        g = g.t()
    # Reuse buffers. The FP64 path matches GoAI's optimizer state.
    # Also time a native FP32 state control for lower-precision inputs.
    dtype = torch.float32 if native and pd != "f64" else torch.float64
    w = p if p.dtype == dtype else torch.empty_like(p, dtype=dtype)
    grad = g if g.dtype == dtype else torch.empty_like(w)
    moment = torch.zeros_like(w)
    estimate = ((idx % 127).float() / 4).to(DTYPES[gd])
    if layout:
        estimate = estimate.t()
    h = torch.zeros_like(w)
    source = estimate if estimate.dtype == dtype else torch.empty_like(w)
    ratio = torch.empty_like(w)
    lr = 1 / 1024

    def refresh():
        if source is not estimate:
            source.copy_(estimate)
        h.lerp_(source, 1 - 0.99)
        return h

    if kind == "hessian":
        return refresh
    refresh()

    def step():
        if w is not p:
            w.copy_(p)
        if grad is not g:
            grad.copy_(g)
        moment.lerp_(grad, 1 - 0.96)
        torch.mul(h, 0.05, out=ratio)
        ratio.clamp_min_(1e-12)
        torch.div(moment, ratio, out=ratio)
        ratio.clamp_(-1, 1)
        w.mul_(1 - lr * 0.01).add_(ratio, alpha=-lr)
        if w is not p:
            p.copy_(w)
        return p

    return step


def main():
    before, after = sys.argv[1:]
    arms = [("before", before), ("after", after), ("torch", None), ("native", None)]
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
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkSophiaPrecision$",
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
