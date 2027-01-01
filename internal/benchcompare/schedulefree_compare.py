"""Interleave GoAI ScheduleFree with PyTorch's eager tensor operations."""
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
    z = p.to(dtype).clone()
    x = z.clone()
    variance = torch.zeros_like(z)
    grad = torch.empty_like(z)
    work = torch.empty_like(z)
    lr, beta, beta2 = 1 / 1024, 0.9, 0.999
    t = 0

    def train():
        torch.lerp(z, x, beta, out=work)
        p.copy_(work)

    def step():
        nonlocal t
        if kind == "switch" and t:
            p.copy_(x)
            train()
            return p
        t += 1
        torch.lerp(z, x, beta, out=work)
        grad.copy_(g).add_(work, alpha=0.01)
        if kind == "sfsgd":
            z.add_(grad, alpha=-lr)
        else:
            variance.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
            torch.div(variance, 1 - beta2 ** t, out=work)
            work.sqrt_().add_(1e-8)
            z.addcdiv_(grad, work, value=-lr)
        x.lerp_(z, 1 / t)
        train()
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
                    [binary, "-test.run=^$", "-test.bench=^BenchmarkScheduleFreePrecision$",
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
