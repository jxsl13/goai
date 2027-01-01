"""Interleave GoAI LAMB with PyTorch's eager tensor operations."""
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
    direction = torch.empty_like(w)
    denom = torch.empty_like(w)
    lr, beta1, beta2 = 1 / 1024, 0.9, 0.999
    t = 0

    def step():
        nonlocal t
        t += 1
        if w is not p:
            w.copy_(p)
        if grad is not g:
            grad.copy_(g)
        moment.lerp_(grad, 1 - beta1)
        variance.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        torch.div(variance, 1 - beta2 ** t, out=denom)
        denom.sqrt_().add_(1e-6)
        torch.div(moment, 1 - beta1 ** t, out=direction)
        direction.div_(denom).add_(w, alpha=0.01)
        wn = torch.linalg.vector_norm(w).item()
        un = torch.linalg.vector_norm(direction).item()
        trust = wn / un if wn > 0 and un > 0 else 1.0
        w.add_(direction, alpha=-lr * trust)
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
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkLAMBPrecision$",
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
