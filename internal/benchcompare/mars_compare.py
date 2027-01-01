"""Interleave GoAI MARS with PyTorch's eager tensor operations."""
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
    other = ((idx % 211 - 105).float() / 1024).to(DTYPES[gd])
    gradients = (g, other.t() if layout else other)
    previous = torch.empty_like(w)
    corrected = torch.empty_like(w)
    moment = torch.zeros_like(w)
    variance = torch.zeros_like(w)
    denom = torch.empty_like(w)
    lr, beta1, beta2 = 1 / 1024, 0.95, 0.99
    factor = 0.025 * beta1 / (1 - beta1)
    t = 0

    def step():
        nonlocal t
        if w is not p:
            w.copy_(p)
        grad = gradients[t % 2]
        corrected.copy_(grad)
        if t:
            corrected.sub_(previous).mul_(factor).add_(grad)
        previous.copy_(grad)
        t += 1
        if kind == "marsclip":
            norm = torch.linalg.vector_norm(corrected).item()
            if norm > 1:
                corrected.mul_(1 / norm)
        moment.lerp_(corrected, 1 - beta1)
        variance.mul_(beta2).addcmul_(corrected, corrected, value=1 - beta2)
        torch.div(variance, 1 - beta2 ** t, out=denom)
        denom.sqrt_().add_(1e-8)
        w.mul_(1 - lr * 0.01).addcdiv_(moment, denom, value=-lr / (1 - beta1 ** t))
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
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkMARSPrecision$",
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
