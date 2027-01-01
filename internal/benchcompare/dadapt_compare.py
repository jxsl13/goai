"""Interleave GoAI DAdapt with PyTorch's eager tensor operations."""
import csv
import os
import subprocess
import sys
import timeit

import torch

from optim_mixed_compare import DTYPES


def fixture(case, native):
    _, pd, gd, shape, *layout = case.split("-")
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
    variance = torch.zeros_like(w)
    accum = torch.zeros_like(w)
    denom = torch.empty_like(w)
    tmp = torch.empty_like(w)
    d = 1 / 1024
    beta1, beta2, beta3 = 0.9, 0.999, 0.999 ** 0.5
    numerator = 0.0

    def step():
        nonlocal d, numerator
        if w is not p:
            w.copy_(p)
        if grad is not g:
            grad.copy_(g)
        dlr = d
        # The distance numerator reads the previous variance and sum.
        torch.sqrt(variance, out=denom).add_(1e-8)
        torch.mul(grad, dlr, out=tmp)
        tmp.mul_(accum).div_(denom)
        increment = tmp.sum().item()
        moment.mul_(beta1).add_(grad, alpha=(1 - beta1) * dlr)
        variance.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        accum.mul_(beta3).add_(grad, alpha=(1 - beta3) * dlr)
        total = torch.abs(accum, out=tmp).sum().item()
        if total == 0:
            return p
        numerator = beta3 * numerator + (1 - beta3) * increment
        d = max(d, numerator / ((1 - beta3) * total))
        torch.sqrt(variance, out=denom).add_(1e-8)
        w.mul_(1 - dlr * 0.01).addcdiv_(moment, denom, value=-1)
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
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkDAdaptPrecision$",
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
